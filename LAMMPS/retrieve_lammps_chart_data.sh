#!/bin/bash
# Thermo rows from out.$JOBID as a JSON array for the "chart" element.
# MAX_POINTS: downsample to at most N rows (default 400; zoom after DONE uses 20000; 0 = all rows).
# THERMO_RUN: run number, latest (default) or all.
# FILTEROPTS: JSON list of keywords to emit; empty = all non-constant keywords.

ARGS=(--chart-data "$JOBDIR" "$JOBID" --max-points "${MAX_POINTS:-400}" --run "${THERMO_RUN:-latest}")
if [ -n "$FILTEROPTS" ] && [ "$FILTEROPTS" != "[]" ]; then
    ARGS+=(--filter "$FILTEROPTS")
fi
python3 lammps_monitor.py "${ARGS[@]}"
