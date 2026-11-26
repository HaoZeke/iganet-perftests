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
  "2026"
  "PyTorch/2.10.0-foss-2026.1-CUDA-13.3.0"   # brings GCC 15.2.0, OpenMPI, CUDA
)
# LibTorch is the torch directory of the PyTorch module: no archive needed.
# Check on a node before building: include/ present, cxx11 ABI, CUDA-aware
# OpenMPI (ompi_info --parsable --all | grep mpi_built_with_cuda_support).
TORCH_MODULES=()
TORCH_GLOB="lib/python3.*/site-packages/torch"   # under $EBROOTPYTORCH
BIN="${HOME}/iganet-perftests/build-gpu/perftest_iganet_mpi_scaling"
ANALYZE="${HOME}/iganet-perftests/scaling/analyze.py"
# ---------------------------------------------------------------------------

module purge
for m in "${MODULES[@]}" "${TORCH_MODULES[@]}"; do module load "$m"; done
TORCH_DIR=$(echo "${EBROOTPYTORCH}"/${TORCH_GLOB})   # also CMAKE_PREFIX_PATH for the build
export LD_LIBRARY_PATH="${TORCH_DIR}/lib:${LD_LIBRARY_PATH:-}"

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
