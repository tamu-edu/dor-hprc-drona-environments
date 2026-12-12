#!/bin/bash
source /etc/profile

# Write one input file per prediction in inputs/, all checked, before anything is queued
[MAKE_INPUTS]

$DRONA_RUNTIME_DIR/schedulers/slurm/drona_wf_driver_sbatch alphafold-batch.job
