#!/bin/bash
# One-line status strip (state, elapsed/limit, step, steps/s, last thermo values, warnings/errors).
# JOB_INFO=no: without the state label (the JOBS card shows it); elapsed/limit stays.
python3 lammps_run_report.py "$JOBDIR" "$JOBID" --status-line ${JOB_INFO:+$([ "$JOB_INFO" = no ] && echo --no-job-info)}
