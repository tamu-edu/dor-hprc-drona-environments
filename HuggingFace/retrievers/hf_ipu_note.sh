#!/bin/bash
# What IPU is good for, and how many are free now: HTML.
cd "$(dirname "$0")" || exit 1
python3 ./hf_ipu_info.py note
