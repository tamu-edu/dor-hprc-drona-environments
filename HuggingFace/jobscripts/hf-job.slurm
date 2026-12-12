#!/bin/bash
#SBATCH --job-name=[JOBNAME]
#SBATCH --time=[TIME] --mem=[MEM]
#SBATCH --nodes=[NODES] --ntasks-per-node=1 --cpus-per-task=[CPUS]
#SBATCH --output=out.%j --error=error.%j
[PARTITION]
[EXTRA]

source ./env.sh   # Hugging Face software and cache for this workflow (also for interactive tests)
[GPU_MONITOR_START]
[PVC_MONITOR_START]
[CPU_MONITOR_START]

[RUN_DOWNLOAD][RUN_INFERENCE][RUN_FINETUNE]
DRONA_EXIT=$?

[GPU_MONITOR_STOP]
[PVC_MONITOR_STOP]
[CPU_MONITOR_STOP]
exit $DRONA_EXIT
