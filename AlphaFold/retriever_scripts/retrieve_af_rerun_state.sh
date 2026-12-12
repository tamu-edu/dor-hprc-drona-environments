#!/bin/bash
# Whether the GPU stage can be re-run (Manage "RE-RUN PREDICTION" card):
#   failed : CPU job completed, GPU job ended without success (failed, timeout, cancelled, out of memory)
#   done   : CPU and GPU job completed (re-run with other settings)
#   AF3 Fast (one job, alphafast.job): the same two states for that job, once its search output
#   (<name>/<name>_data.json) exists; the re-run predicts again on it.
#   (empty): reduced_dbs (one job), CPU stage / search not completed, GPU job still pending/running, a Fast run
#            created before re-runs (no AFAST_RERUN line), or the intermediate files the GPU stage needs were
#            removed (.drona/af_cleaned)
# Param: DRONA_ID (workflow record).
python3 - <<'PYEOF'
import glob, os, subprocess, sys
sys.path.insert(0, os.path.join(os.environ.get("DRONA_RUNTIME_DIR", ""), "db_access"))
from drona_workflow import workflow_job_ids, workflow_location  # Drona >= 2.3
wf = os.environ.get("DRONA_ID", "").strip()
try:
    ids = workflow_job_ids(wf)
    loc = workflow_location(wf) or ""
    if loc and os.path.exists(os.path.join(loc, ".drona", "af_cleaned")):
        ids = []
except Exception:
    ids, loc = [], ""


def fast_rerun_ready(loc):
    """AF3 Fast run whose job file supports re-runs and whose search output exists."""
    try:
        with open(os.path.join(loc, "alphafast.job")) as f:
            if "\nAFAST_RERUN=" not in f.read():
                return False
        with open(os.path.join(loc, "af3_output_dir.txt")) as f:
            base = f.read().strip()
    except OSError:
        return False
    return any("_rerun_" not in os.path.basename(os.path.dirname(d))
               for d in glob.glob(os.path.join(base, "*", "*_data.json")))


fast = bool(loc) and len(ids) == 1 and os.path.isfile(os.path.join(loc, "alphafast.job"))
if fast and not fast_rerun_ready(loc):
    raise SystemExit(0)
if len(ids) < 2 and not fast:
    raise SystemExit(0)
try:
    out = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ids[0] + "," + ids[-1], "--format=JobID,State"],
                                  universal_newlines=True, stderr=subprocess.DEVNULL)
except Exception:
    raise SystemExit(0)
state = {}
for line in out.splitlines():
    p = line.split("|")
    if len(p) >= 2:
        state[p[0]] = p[1].split()[0]
cpu, gpu = state.get(ids[0], ""), state.get(ids[-1], "")
if fast:
    cpu = "COMPLETED"   # the search finished (its output exists); the job's own state decides
if cpu != "COMPLETED":
    raise SystemExit(0)
if gpu == "COMPLETED":
    print("done")
elif gpu in ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"):
    print("failed")
PYEOF
