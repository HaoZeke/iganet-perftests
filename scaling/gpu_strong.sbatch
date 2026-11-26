#!/usr/bin/env bash
#SBATCH --job-name=iga-gpu-strong
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=18
#SBATCH --partition=gpu_a100
#SBATCH --gpus-per-node=4
#SBATCH --output=iga-gpu-strong-%j.out
# strong scaling of data-parallel IgANet training on one node with 4 GPUs: 1, 2 and 4
# ranks, one GPU per rank chosen by guess_device_index (rank modulo device count).
# Submit with: sbatch gpu_strong.sbatch   (cwd: the directory for the logs)
set -euo pipefail

# ---------------------------------------------------------------------------
# SITE VARIABLES: module names and paths differ per site, edit this block only
# ---------------------------------------------------------------------------
MODULES=(
  "2024"
  "foss/2024a"
  "CUDA/12.6.0"
)
# LibTorch with CUDA: either an unpacked archive
#   libtorch-cxx11-abi-shared-with-deps-2.5.1+cu124.zip
# (bundles the CUDA runtime; the node needs a driver for CUDA >= 12.4) or the
# site's PyTorch module used through its torch directory. In the second case
# set TORCH_MODULES and TORCH_DIR=$EBROOTPYTORCH/lib/python3.X/site-packages/torch
TORCH_MODULES=()
LIBTORCH_DIR="${HOME}/libtorch-cu124"
BIN="${HOME}/iganet-perftests/build-gpu/perftest_iganet_mpi_scaling"
ANALYZE="${HOME}/iganet-perftests/scaling/analyze.py"
# ---------------------------------------------------------------------------

module purge
for m in "${MODULES[@]}" "${TORCH_MODULES[@]}"; do module load "$m"; done
export LD_LIBRARY_PATH="${LIBTORCH_DIR}/lib:${LD_LIBRARY_PATH:-}"

export IGANET_DEVICE=CUDA
export IGANET_DEVICE_COUNT=4
export IGANET_SCALING_WEAK=0
export IGANET_SCALING_POINTS=8388608      # points of the whole problem
export IGANET_SCALING_STEPS=20
export IGANET_SCALING_NCOEFFS=12
export IGANET_SCALING_NLAYERS=2
export IGANET_SCALING_NNEURONS=120
export OMP_NUM_THREADS=18
export IGANET_INTRAOP_NUM_THREADS=18

# CUDA-aware MPI is used when the library reports it; 0 forces host staging.
# Both settings run so that the cost of staging shows up in t_reduce.
for aware in 1 0; do
  export IGANET_MPI_CUDA_AWARE=${aware}
  for R in 1 2 4; do
    echo "# case ranks=${R} cuda_aware=${aware} job=${SLURM_JOB_ID}"
    srun --ntasks="${R}" --cpus-per-task=18 --gpus-per-node=4 --cpu-bind=cores --exact \
         "${BIN}" --gtest_filter='IgANetMPIScaling.train'
  done
done

echo "# analysis (the cuda_aware=1 and 0 runs of one rank count share a group; compare t_reduce by hand)"
python3 -I "${ANALYZE}" "iga-gpu-strong-${SLURM_JOB_ID}.out"
