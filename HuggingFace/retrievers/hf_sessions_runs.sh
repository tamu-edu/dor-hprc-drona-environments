#!/bin/bash
# Rows of the My runs table: JSON
cd "$(dirname "$0")" || exit 1
python3 ./hf_sessions.py runs
