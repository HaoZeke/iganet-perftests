#!/usr/bin/env bash
#SBATCH --job-name=iga-cpu-strong
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --partition=genoa
#SBATCH --output=iga-cpu-strong-%j.out
# strong scaling of data-parallel IgANet training on one many-core CPU node.
# The allocation holds 192 one-core tasks; every srun step below asks for its own
# task and thread counts (ranks x threads <= 192 cores).
# Submit with: sbatch cpu_strong.sbatch   (cwd: the directory for the logs)
set -euo pipefail

# ---------------------------------------------------------------------------
# SITE VARIABLES: module names and paths differ per site, edit this block only
# ---------------------------------------------------------------------------
MODULES=(
  "2024"
  "foss/2024a"
  "CMake/3.29.3-GCCcore-13.3.0"
)
TORCH_MODULES=()                        # leave empty to use a LibTorch archive
LIBTORCH_DIR="${HOME}/libtorch"         # unpacked libtorch-cxx11-abi (CPU)
BIN="${HOME}/iganet-perftests/build/perftest_iganet_mpi_scaling"
ANALYZE="${HOME}/iganet-perftests/scaling/analyze.py"
# ---------------------------------------------------------------------------

module purge
for m in "${MODULES[@]}" "${TORCH_MODULES[@]}"; do module load "$m"; done
export LD_LIBRARY_PATH="${LIBTORCH_DIR}/lib:${LD_LIBRARY_PATH:-}"

export IGANET_DEVICE=CPU
export IGANET_SCALING_WEAK=0
export IGANET_SCALING_POINTS=4194304     # points of the whole problem
export IGANET_SCALING_STEPS=20
export IGANET_SCALING_NCOEFFS=12
export IGANET_SCALING_NLAYERS=2
export IGANET_SCALING_NNEURONS=120
export OMP_PROC_BIND=close
export OMP_PLACES=cores

CASES="1:1 2:1 4:1 8:1 16:1 32:1 64:1 96:1 192:1 1:192 2:96 4:48 8:24 16:12 24:8 48:4 96:2"     # "ranks:threads" pairs

for case in ${CASES}; do
  R=${case%%:*}
  T=${case##*:}
  export OMP_NUM_THREADS=${T}
  export IGANET_INTRAOP_NUM_THREADS=${T}
  echo "# case ranks=${R} threads=${T} job=${SLURM_JOB_ID}"
  srun --ntasks="${R}" --cpus-per-task="${T}" --cpu-bind=cores --exact \
       "${BIN}" --gtest_filter='IgANetMPIScaling.train'
done

echo "# analysis"
python3 -I "${ANALYZE}" "iga-cpu-strong-${SLURM_JOB_ID}.out"
