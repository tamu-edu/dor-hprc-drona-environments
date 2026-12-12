#!/bin/bash
#SBATCH --job-name=[JOBNAME]
#SBATCH --time=[TIME] --mem=[MEM]
#SBATCH --nodes=[NODES] --ntasks-per-node=1 --cpus-per-task=[CPUS]
#SBATCH --output=out.%j --error=error.%j
[PARTITION]
[EXTRA]

source ./env.sh   # PyTorch software for this workflow (also for interactive tests)
[GPU_MONITOR_START]
[PVC_MONITOR_START]
[CPU_MONITOR_START]

export DRONA_DEVICE=[DEVICE]   # cuda (NVIDIA GPU), xpu (Intel GPU) or cpu
[NPROC_LINE]
export MASTER_ADDR=$(hostname -s) MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))   # rendezvous on the first node

# One launcher per node; it starts one training process per accelerator with torchrun.
# The code runs from code/, the copy of your project made when the job was submitted.
cd code || exit 1
srun --ntasks-per-node=1 --cpus-per-task=$SLURM_CPUS_PER_TASK --kill-on-bad-exit=1 \
    bash ../.drona/drona_torch_launch.sh [ENTRY] [ARGS]
DRONA_EXIT=$?
cd ..

[GPU_MONITOR_STOP]
[PVC_MONITOR_STOP]
[CPU_MONITOR_STOP]
exit $DRONA_EXIT
