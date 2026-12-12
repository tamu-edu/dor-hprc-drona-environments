#!/bin/bash
# Session status and the answers of the inference runs, newest first: HTML. JOB_DIR, JOBID, STATUS.
cd "$(dirname "$0")" || exit 1
python3 ./hf_results.py html
