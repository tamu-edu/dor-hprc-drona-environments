#!/bin/bash
# Runs in out.$JOBID as options for the "Run" dropdown of the thermo plots.
python3 lammps_monitor.py --get-runs "$JOBDIR" "$JOBID"
