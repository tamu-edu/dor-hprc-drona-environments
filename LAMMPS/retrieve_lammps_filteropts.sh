#!/bin/bash
python3 lammps_monitor.py --get-opts "$JOBDIR" "$JOBID" --run "${THERMO_RUN:-latest}"
