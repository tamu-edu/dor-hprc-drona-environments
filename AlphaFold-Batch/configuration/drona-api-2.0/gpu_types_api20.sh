#!/bin/bash
# Only for Drona with environment API 2.0 (../set_drona_api.py): the GPU types this Slurm cluster has, after "any".
# A GPU without a type in Slurm (gres gpu:8) has no entry of its own; "any" covers it.
timeout 5 sinfo -h -o "%G" 2>/dev/null | python3 -c '
import json, re, sys
types = sorted(set(re.findall(r"gpu:([a-z]\w*)", sys.stdin.read().lower())) - {"pvc", "ve"})   # not NVIDIA
print(json.dumps([{"value": "any", "label": "Any GPU (first available)"}]
                 + [{"value": t, "label": t.upper()} for t in types]))
'
