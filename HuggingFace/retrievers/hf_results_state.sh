#!/bin/bash
# Inference results of the job: NONE, ONCE, OPEN (session takes runs) or ENDED. JOB_DIR, JOBID, STATUS.
cd "$(dirname "$0")" || exit 1
python3 ./hf_results.py state
