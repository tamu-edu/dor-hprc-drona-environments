#!/bin/bash
#SBATCH --job-name=[JOBNAME]
#SBATCH --time=[TIME] --mem=[MEM]
#SBATCH --ntasks=[TASKS] --nodes=[NODES] --cpus-per-task=[CPUS]
#SBATCH --output=out.%j --error=error.%j
[PARTITION]
[EXTRA]

module purge
module load WebProxy

[setupEnv]

[GPU_MONITOR_START]
[PVC_MONITOR_START]
[CPU_MONITOR_START]

python3 [fmainscript]
DRONA_EXIT=$?

[GPU_MONITOR_STOP]
[PVC_MONITOR_STOP]
[CPU_MONITOR_STOP]
exit $DRONA_EXIT
