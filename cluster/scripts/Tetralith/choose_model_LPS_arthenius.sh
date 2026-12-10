#!/bin/bash -l

#SBATCH -A naiss2026-4-20
#SBATCH -J TVSAR_select
#SBATCH -A YOUR_ALLOCATION-cpu
#SBATCH -p cpu
#SBATCH -t 4:00:00
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH --array=1

#SBATCH --mail-user=ganna.fagerberg@stat.su.se
#SBATCH --mail-type=END,FAIL

#SBATCH -o /home/x_ganfa/slurm_logs/%A_%a.out

set -euo pipefail


############################################################
# 1. Load Julia and R
############################################################

module load Julia/1.10.11

# Replace with actual module from "module spider R"
module load R/4.5.2

# Needed by RCall
export R_HOME="$(R RHOME)"
export LD_LIBRARY_PATH="${R_HOME}/lib:${LD_LIBRARY_PATH:-}"

# R packages installed separately on Arrhenius
export R_LIBS_USER="${HOME}/R/4.5-library"

############################################################
# 2. Locations
############################################################

PROJECT_DIR="/home/x_ganfa/TVSAR_FORECAST"

SCRIPT="${PROJECT_DIR}/cluster/scripts/choose_model_LPS.jl"

DATA_FILE="/home/x_ganfa/AustralianElecPriceDemand202512_hourly.csv"

RESULTS_DIR="/home/x_ganfa/TVSAR_results"

mkdir -p "${RESULTS_DIR}"

############################################################
# 3. Experiment settings
############################################################

export TVSAR_ACTION="run"
export TVSAR_RUN_SIZE="full"

export TVSAR_DATA_FILE="${DATA_FILE}"
export TVSAR_RESULTS_DIR="${RESULTS_DIR}"

# Limit Julia to the allocated CPU core
export JULIA_NUM_THREADS=1

############################################################
# 4. Information in SLURM log
############################################################


echo "=============================================="
echo "SLURM job ID       : ${SLURM_JOB_ID}"
echo "SLURM array task   : ${SLURM_ARRAY_TASK_ID}"
echo "Project            : ${PROJECT_DIR}"
echo "Script             : ${SCRIPT}"
echo "Data               : ${DATA_FILE}"
echo "Results            : ${RESULTS_DIR}"
echo "Julia version      : $(julia --version)"
echo "R version          : $(R --version | head -n 1)"
echo "=============================================="

############################################################
# 5. Run Julia
############################################################

srun julia \
    --project="${PROJECT_DIR}" \
    "${SCRIPT}"