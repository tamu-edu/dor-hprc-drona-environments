#!/bin/bash
source /etc/profile

# Copy the project into code/ (the adapted files from the preview are kept), then submit the job
[SNAPSHOT]
[REMEMBER_VENV]
$DRONA_RUNTIME_DIR/schedulers/slurm/drona_wf_driver_sbatch pytorch-job.slurm
