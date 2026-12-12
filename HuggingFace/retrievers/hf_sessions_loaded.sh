#!/bin/bash
# Models that are loaded now: JSON options (value: workflow id)
cd "$(dirname "$0")" || exit 1
python3 ./hf_sessions.py loaded
