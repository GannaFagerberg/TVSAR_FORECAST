#!/bin/bash -l

#SBATCH -A naiss2026-4-20
#SBATCH -J TVSAR_select
#SBATCH -t 4:00:00
#SBATCH -c 1
#SBATCH --mem=32G
#SBATCH --array=1-80

#SBATCH --mail-user=ganna.fagerberg@stat.su.se
#SBATCH --mail-type=END,FAIL

#SBATCH -o /home/x_ganfa/slurm_logs/%A_%a.out


############################################################
# 1. Load Julia and R
############################################################

module load julia/1.10.2-bdist
module load R/4.4.0-hpc1-gcc-11.3.0-bare

# Needed by RCall
export R_HOME="$(R RHOME)"
export LD_LIBRARY_PATH="${R_HOME}/lib:${LD_LIBRARY_PATH}"

# Needed to find the user-installed R package `forecast`
export R_LIBS_USER="/home/x_ganfa/R/4.4.0-library"


############################################################
# 2. Locations
############################################################

PROJECT_DIR="/home/x_ganfa/TVSAR_FORECAST"

SCRIPT="${PROJECT_DIR}/cluster/scripts/choose_model_LPS.jl"

DATA_FILE="/home/x_ganfa/AustralianElecPriceDemand202512_hourly.csv"

RESULTS_DIR="/home/x_ganfa/TVSAR_results"


############################################################
# 3. Experiment settings
############################################################

export TVSAR_ACTION="run"
export TVSAR_RUN_SIZE="full"

export TVSAR_DATA_FILE="${DATA_FILE}"
export TVSAR_RESULTS_DIR="${RESULTS_DIR}"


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
echo "=============================================="


############################################################
# 5. Run Julia
############################################################

julia \
    --project="${PROJECT_DIR}" \
    "${SCRIPT}"