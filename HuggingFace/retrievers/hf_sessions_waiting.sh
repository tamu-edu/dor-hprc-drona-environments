#!/bin/bash
# Model sessions that are not loaded yet: HTML
cd "$(dirname "$0")" || exit 1
python3 ./hf_sessions.py waiting
