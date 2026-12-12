#!/usr/bin/env python3
"""IPU runs in the form (Python 3.6+, standard library only). These runs have no Slurm job; files/hf_ipu_run.py
describes their files in <run folder>/ipu.

    hf_ipu_info.py note     HTML for Run a model: what IPU is good for, and how many are free now
    hf_ipu_info.py state    NONE (not an IPU run), ACTIVE or ENDED, for JOB_DIR
    hf_ipu_info.py html     status, answers and log of the run in JOB_DIR
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from hf_results import block, clock, esc, read   # noqa: E402
from site_config import ipu_site                 # noqa: E402

LOST = 180          # seconds without a sign of life (hf_ipu_run.py writes every 20 s)
ENDS = {"done": ("success", "Finished", ""),
        "failed": ("danger", "Failed", "see the log below"),
        "stopped": ("secondary", "Stopped", ""),
        "timeout": ("danger", "Stopped at its run time", "give it more time, or fewer inputs"),
        "lost": ("danger", "Lost", "the IPU node no longer reports on this run; run it again")}


def free(site):
    """(free, healthy) IPUs of the node, asked over ssh; None when it does not answer."""
    command = "%s >/dev/null 2>&1; gc-monitor -j" % (site["setup"] or "true")
    try:
        out = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o",
                              "StrictHostKeyChecking=accept-new", site["host"], "bash -c '%s'" % command],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20).stdout.decode()
        ipus = [i for card in json.loads(out)["cards"] for i in card["ipus"]]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None
    healthy = [i for i in ipus if not str(i.get("Error") or "").strip()]
    return sum(1 for i in healthy if not str(i.get("PID") or "").strip(" -")), len(healthy)


def note():
    site = ipu_site()
    if not site:
        return ""
    found = free(site)
    now = ("<b>%d of %d IPUs are free</b> on %s." % (found[0], found[1], esc(site["host"])) if found else
           "<b>%s does not let you in, or is down.</b> %s" % (esc(site["host"]), esc(site["access"])))
    return ("<div style='background:#fff8e1;border:1px solid #ffe082;border-radius:8px;padding:8px 14px;margin:2px 0 6px 0;"
            "color:#6d5200'><b>IPU (experimental): small models, no queue.</b> Good when the GPUs are busy, and for many short "
            "inputs. %s The run first compiles the model, which takes minutes. Works with models of up to about 1 billion "
            "parameters, from before late 2024, also ones you fine-tuned on a GPU. For larger or newer models, long texts or a "
            "model session, choose a GPU. At most %d IPUs and %g hours per run.</div>"
            % (now, site["max_ipus"], site["max_hours"]))


def load(job_dir):
    """The run's state, "lost" when it stopped reporting; {} when this is not an IPU run."""
    state = read(os.path.join(job_dir, "ipu", "state.json")) if job_dir.startswith("/") else {}
    if state.get("state") == "running" and time.time() - int(state.get("updated") or 0) > LOST:
        state["state"] = "lost"
    return state


def log_lines(path, count=60):
    """The end of the log; a progress bar counts as its last state."""
    try:
        with open(path, "rb") as fh:
            fh.seek(max(os.path.getsize(path) - 60000, 0))
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    lines = [line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n")]
    return "\n".join(lines[-count:])


def page(job_dir):
    state = load(job_dir)
    if not state:
        return ""
    where = "%s, started %s" % (state.get("host", "IPU node"), clock(state.get("started")))
    if state["state"] == "running":
        stopping = os.path.exists(os.path.join(job_dir, "ipu", "stop"))
        color, label, more = "primary", "Stopping" if stopping else "Running", "stops at %s at the latest" % clock(state.get("limit"))
    else:
        color, label, more = ENDS.get(state["state"], ("secondary", state["state"], ""))
        where += ", ended %s" % clock(state.get("updated"))
    more = state.get("message") or more
    out = ["<div style='margin-bottom:8px'><span class='badge bg-%s'>%s</span> <span class='text-muted'>%s</span></div>"
           % (color, esc(label), esc(" · ".join(x for x in (where, more) if x)))]
    results = os.path.join(job_dir, "results")
    if os.path.isfile(os.path.join(results, "results.json")):
        out.append(block("results", results, True))
    text = log_lines(os.path.join(job_dir, "ipu", "run.log"))
    out.append("<details id='hf-ipu-log'%s style='border-top:1px solid #e9ecef;padding:6px 0'><summary><b>log</b></summary>"
               "<pre style='white-space:pre-wrap;margin:0'>%s</pre></details>"
               % ("" if state["state"] == "done" else " open", esc(text) or "(empty)"))
    return "\n".join(out)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    job_dir = os.environ.get("JOB_DIR", "").strip()
    if what == "note":
        out = note()
    elif what == "state":
        state = load(job_dir).get("state")
        out = "ACTIVE" if state == "running" else "ENDED" if state else "NONE"
    elif what == "html":
        out = page(job_dir)
    else:
        sys.exit(__doc__)
    sys.stdout.buffer.write((out + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
