#!/bin/bash
# Hub search of the dataset field (SEARCH_QUERY): JSON options
cd "$(dirname "$0")" || exit 1
python3 ./hf_hub.py search dataset
