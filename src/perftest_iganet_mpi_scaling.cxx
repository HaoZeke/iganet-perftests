/**
   @file perftests/perftest_iganet_mpi_scaling.cxx

   @brief Scaling of data-parallel IgANet training over MPI processes

   Trains a three-dimensional function-fitting IgANet for a fixed
   number of Adam or L-BFGS steps. The collocation points are split over
   the MPI processes. The test prints one line of `key=value` pairs
   that the script `scaling/analyze.py` turns into speedup, efficiency
   and time-split tables.

   The test is configured with the following environment variables

   IGANET_SCALING_POINTS      - collocation points of the whole problem
                                (strong scaling) or per process (weak
                                scaling), default 262144
   IGANET_SCALING_WEAK        - 1: weak scaling, points per process fixed
   IGANET_SCALING_STEPS       - number of timed optimizer steps, default 20
   IGANET_SCALING_NCOEFFS     - B-spline coefficients per direction of the
                                solution, default 12
   IGANET_SCALING_NLAYERS     - hidden layers, default 2
   IGANET_SCALING_NNEURONS    - neurons per hidden layer, default 120
   IGANET_SCALING_OPTIMIZER   - adam (default) or lbfgs
   IGANET_SCALING_PACK        - 1 (default): reduce all gradients in one
                                buffer, 0: tensor by tensor
   IGANET_DEVICE              - CPU or CUDA
   IGANET_INTRAOP_NUM_THREADS - threads per process

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include <torch/cuda.h>
#include <perftest_config.hpp>

namespace {

using real_t = double;

using inputs_t = std::tuple<iganet::S<iganet::UniformBSpline<real_t, 3, 1, 1, 1>>>;
using outputs_t =
    std::tuple<iganet::S<iganet::UniformBSpline<real_t, 1, 2, 2, 2>>>;

/// @brief Fitting of sin(pi x) sin(pi y) sin(pi z) at collocation points
template <typename Optimizer>
class Fitting : public iganet::IgANet<Optimizer, inputs_t, outputs_t> {
private:
  using Base = iganet::IgANet<Optimizer, inputs_t, outputs_t>;

  /// @brief Collocation points owned by this process
  std::array<torch::Tensor, 3> xi_;

  /// @brief Reference values at the collocation points
  torch::Tensor target_;

public:
  using Base::Base;

  /// @brief Sets the collocation points of this process
  void points(const std::array<torch::Tensor, 3> &xi) {
    xi_ = xi;
    target_ = sin(M_PI * xi_[0]) * sin(M_PI * xi_[1]) * sin(M_PI * xi_[2]);
  }

  bool epoch(int64_t epoch) override {
    if (epoch == 0) {
      Base::inputs(epoch);
      return true;
    }
    return false;
  }

  torch::Tensor loss(const torch::Tensor &outputs, int64_t epoch) override {
    Base::outputs(outputs.flatten());
    return torch::mse_loss(*Base::template output<0>().eval(xi_)[0], target_);
  }
};

} // namespace

TEST(IgANetMPIScaling, train) {
  using namespace iganet::literals;

  const int ranks = iganet::mpi::size();
  const bool weak = iganet::utils::getenv("IGANET_SCALING_WEAK", 0_i64) != 0;
  const int64_t points = iganet::utils::getenv("IGANET_SCALING_POINTS", 262144_i64);
  const int64_t steps = iganet::utils::getenv("IGANET_SCALING_STEPS", 20_i64);
  const int64_t ncoeffs = iganet::utils::getenv("IGANET_SCALING_NCOEFFS", 12_i64);
  const int64_t nlayers = iganet::utils::getenv("IGANET_SCALING_NLAYERS", 2_i64);
  const int64_t nneurons = iganet::utils::getenv("IGANET_SCALING_NNEURONS", 120_i64);
  const bool pack = iganet::utils::getenv("IGANET_SCALING_PACK", 1_i64) != 0;
  const bool lbfgs =
      iganet::utils::getenv("IGANET_SCALING_OPTIMIZER", std::string("adam")) ==
      "lbfgs";

  const int64_t global_points = weak ? points * ranks : points;
  ASSERT_EQ(global_points % ranks, 0);

  auto run = [&]<typename Optimizer>() {
    torch::manual_seed(1234);

    std::vector<int64_t> layers(nlayers, nneurons);
    std::vector<std::vector<std::any>> activations(
        nlayers, std::vector<std::any>{iganet::activation::sigmoid});
    activations.emplace_back(std::vector<std::any>{iganet::activation::none});

    Fitting<Optimizer> net(
        layers, activations,
        std::tuple{iganet::utils::to_array(2_i64, 2_i64, 2_i64)},
        std::tuple{iganet::utils::to_array(ncoeffs, ncoeffs, ncoeffs)});

    if constexpr (std::is_same_v<Optimizer, torch::optim::LBFGS>)
      net.optimizerReset(torch::optim::LBFGSOptions()
                             .line_search_fn("strong_wolfe")
                             .max_iter(4)
                             .history_size(10)
                             .tolerance_grad(1e-14)
                             .tolerance_change(1e-16));
    else
      net.optimizerReset(torch::optim::AdamOptions(1e-2));

    net.options()
        .min_loss(0.0)
        .min_loss_change(0.0)
        .min_loss_rel_change(0.0)
        .mpi_pack_gradients(pack)
        .mpi_check_interval(0);

    // The global point set is drawn in chunks of chunk_points columns, chunk
    // c with seed 4711 + c, so it does not depend on the number of
    // processes. Each process draws only the chunks that overlap its block
    // of iganet::mpi::share(global_points) points, so its memory does not
    // grow with the number of processes in weak scaling.
    torch::TensorOptions topt = iganet::Options<real_t>{};
    constexpr int64_t chunk_points = 4096;
    const int64_t local_points = iganet::mpi::share(global_points);
    const int64_t first = iganet::mpi::rank() * local_points;
    const int64_t last = first + local_points;
    std::vector<torch::Tensor> pieces;
    for (int64_t c = first / chunk_points; c * chunk_points < last; ++c) {
      const int64_t begin = c * chunk_points;
      const int64_t length = std::min(chunk_points, global_points - begin);
      torch::manual_seed(4711 + c);
      auto chunk = torch::rand({3, length}, topt);
      const int64_t lo = std::max(first, begin) - begin;
      const int64_t hi = std::min(last, begin + length) - begin;
      pieces.push_back(chunk.narrow(1, lo, hi - lo));
    }
    auto block = torch::cat(pieces, 1);
    net.points({block[0].contiguous(), block[1].contiguous(),
                block[2].contiguous()});

    // One untimed step initializes buffers and caches
    net.options().max_epoch(1);
    net.train();
    net.resetStatistics();

    // Device work is asynchronous: wait for it before each clock reading
    const bool cuda = topt.device().is_cuda();
    if (cuda)
      torch::cuda::synchronize();
    MPI_Barrier(MPI_COMM_WORLD);
    auto t0 = std::chrono::steady_clock::now();
    net.options().max_epoch(steps);
    net.train();
    if (cuda)
      torch::cuda::synchronize();
    MPI_Barrier(MPI_COMM_WORLD);
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();

    const double loss = net.evaluateLoss();
    const auto &st = net.statistics();

    // Largest time over the processes: the slowest process sets the pace
    double local[4] = {st.compute_seconds, st.reduce_seconds,
                       st.update_seconds, wall};
    double slowest[4];
    MPI_Reduce(local, slowest, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (iganet::mpi::rank() == 0) {
      const double n = static_cast<double>(st.steps);
      std::cout << std::setprecision(17)
                << "IGANET_SCALING ranks=" << ranks
                << " threads=" << at::get_num_threads()
                << " device=" << topt.device().str()
                << " optimizer=" << (lbfgs ? "lbfgs" : "adam")
                << " mode=" << (weak ? "weak" : "strong")
                << " pack=" << (pack ? 1 : 0)
                << " points_global=" << global_points
                << " points_per_rank=" << global_points / ranks
                << " parameters=" << net.nparameters()
                << " steps=" << st.steps
                << " evaluations=" << st.evaluations
                << " reductions=" << st.reductions
                << " bytes_per_reduction=" << st.bytes_per_reduction
                << " bytes_per_step="
                << (st.steps ? st.bytes_per_reduction * st.reductions / st.steps : 0)
                << " t_fwd_bwd=" << slowest[0] / n
                << " t_reduce=" << slowest[1] / n
                << " t_update=" << slowest[2] / n
                << " t_step=" << slowest[3] / n << " loss=" << loss
                << std::endl;
    }
  };

  if (lbfgs)
    run.template operator()<torch::optim::LBFGS>();
  else
    run.template operator()<torch::optim::Adam>();
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  iganet::init();
  int result = RUN_ALL_TESTS();
  iganet::finalize();
  return result;
}
