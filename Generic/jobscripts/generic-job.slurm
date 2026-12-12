#!/bin/bash
#SBATCH --job-name=[JOBNAME]
#SBATCH --time=[TIME] --mem=[MEM]
#SBATCH --ntasks=[TASKS] --nodes=[NODES] --cpus-per-task=[CPUS]
#SBATCH --output=out.%j --error=error.%j
[PARTITION]
[EXTRA]

module purge
module load WebProxy [MODULES]
[GPU_MONITOR_START]
[PVC_MONITOR_START]
[CPU_MONITOR_START]
# ADD YOUR COMMANDS BELOW
[COMMANDS]

[IMPORTSCRIPT]
DRONA_EXIT=$?  # result of the last command: the job fails when it fails

[GPU_MONITOR_STOP]
[PVC_MONITOR_STOP]
[CPU_MONITOR_STOP]
exit $DRONA_EXIT
