#!/bin/bash
# Status, answers and log of the IPU run in JOB_DIR: HTML.
cd "$(dirname "$0")" || exit 1
python3 ./hf_ipu_info.py html
