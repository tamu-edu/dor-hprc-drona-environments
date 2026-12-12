#!/bin/bash
# IPU run in JOB_DIR: NONE, ACTIVE or ENDED.
cd "$(dirname "$0")" || exit 1
python3 ./hf_ipu_info.py state
