#!/bin/bash
# Accelerator availability card: the shared drona_gpu_availability.sh retriever (plain sinfo, found
# through the scheduler's retriever directory) rendered by gputable.py.
cd "$(dirname "$0")" || exit 1
AVAIL=$(PYTHONPATH="$DRONA_RUNTIME_DIR" python3 -c 'import drona_runtime_paths as p; print(p.find_retriever("drona_gpu_availability.sh") or "")' 2>/dev/null)
if [ -n "$AVAIL" ]; then
    bash "$AVAIL" | python3 ./gputable.py
else
    echo '{"types": []}' | python3 ./gputable.py
fi
