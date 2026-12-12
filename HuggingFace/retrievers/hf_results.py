#!/usr/bin/env python3
"""Inference results under My runs and for a loaded model (Python 3.6+, standard library only).

    hf_results.py state    NONE (no inference results), ONCE, OPEN (the session takes new runs) or ENDED
    hf_results.py html     session status and the answers, newest run first

WORKFLOW: a workflow with a loaded model (Use a loaded model), or
JOB_DIR: the workflow's folder, JOBID: the selected job, STATUS: its state (PENDING, RUNNING, DONE).
hf_infer.py describes the files. Only clock times are shown, no "x s ago": the HTML then changes only when
something happened, and the page keeps its place between refreshes.
"""
import html
import json
import os
import re
import sys
import time

MAX_RUNS = 15
MAX_SAMPLES = 20
MAX_CHARS = 4000


def esc(text):
    return html.escape(str(text), quote=True)


def read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def clock(value):
    try:
        return time.strftime("%H:%M", time.localtime(int(value)))
    except (TypeError, ValueError):
        return ""


def run_folders(results):
    """run-NNN folders, newest first."""
    try:
        names = [n for n in os.listdir(results) if re.match(r"^run-\d+$", n)]
    except OSError:
        return []
    return sorted(names, key=lambda n: int(n[4:]), reverse=True)


def view(job_dir, session, status):
    if session:
        # A killed job can't write "ended": the job's own state decides first
        return "OPEN" if status == "RUNNING" and session.get("state") != "ended" else "ENDED"
    results = os.path.join(job_dir, "results")
    if run_folders(results) or "results" in read(os.path.join(results, "results.json")):
        return "ONCE"
    return "NONE"


def status_line(session, state):
    runs = session.get("runs", 0)
    count = "%s run%s" % (runs, "" if runs == 1 else "s")
    if state == "ENDED":
        reason = session.get("reason") or "the job is no longer running"
        return "secondary", "Ended", "%s · %s" % (count, reason)
    end = clock(session.get("job_end"))
    limit = " · job time limit %s" % end if end else ""
    what = session.get("state")
    if what == "loading":
        return "warning text-dark", "Loading the model", "Runs you send now wait until it is loaded" + limit
    if what == "busy":
        return "primary", "Generating", "%s%s" % (os.path.basename(session.get("folder", "")), limit)
    return "success", "Ready", "%s · waits for the next run until %s%s" % (
        count, clock(session.get("idle_until")), limit)


def answers(data):
    parts = []
    results = data.get("results") or []
    for r in results[:MAX_SAMPLES]:
        text, prompt = str(r.get("output", "")), str(r.get("prompt", ""))
        cut = "<div class='text-muted'>… cut here; the full text is in results.txt</div>" if len(text) > MAX_CHARS else ""
        parts.append(
            "<div style='margin:8px 0 12px 0'>"
            "<div style='font-weight:600;white-space:pre-wrap;overflow-wrap:anywhere'>%s</div>"
            "<div style='white-space:pre-wrap;overflow-wrap:anywhere;border-left:3px solid #FFD21E;padding-left:10px;"
            "margin-top:4px'>%s</div>%s</div>"
            % (esc(prompt[:1000] + ("…" if len(prompt) > 1000 else "")),
               esc(text[:MAX_CHARS]) or "<i>(empty answer)</i>", cut))
    if len(results) > MAX_SAMPLES:
        parts.append("<div class='text-muted'>%d more in results.txt</div>" % (len(results) - MAX_SAMPLES))
    return "".join(parts)


def settings(summary):
    gen = summary.get("generation") or {}
    bits = [str(summary.get("finished", ""))[11:16],
            "%s new tokens, %s tokens/s" % (summary.get("new_tokens", "?"), summary.get("tokens_per_second", "?"))]
    if gen.get("do_sample", True):
        bits.append("temperature %s, top-p %s, top-k %s" % (gen.get("temperature"), gen.get("top_p"), gen.get("top_k")))
    else:
        bits.append("greedy")
    bits.append("seed %s" % summary.get("seed", "?"))
    if summary.get("system_prompt"):
        bits.append("system: %s" % str(summary["system_prompt"])[:80])
    return " · ".join(b for b in bits if b)


def block(title, folder, is_open):
    data, error = read(os.path.join(folder, "results.json")), read(os.path.join(folder, "error.json"))
    if error:
        info, body = "failed", "<div class='text-danger' style='white-space:pre-wrap;overflow-wrap:anywhere'>%s</div>" % esc(
            str(error.get("error", ""))[:MAX_CHARS])
    elif data:
        info, body = settings(data.get("summary") or {}), answers(data)
    else:
        info, body = "no answers (yet)", ""
    return ("<details id='hf-%s'%s style='border-top:1px solid #e9ecef;padding:6px 0'>"
            "<summary><b>%s</b> <span class='text-muted' style='font-size:var(--drona-text-data)'>%s</span></summary>"
            "%s</details>" % (esc(title), " open" if is_open else "", esc(title), esc(info), body))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "html"
    job_dir = os.environ.get("JOB_DIR", "").strip()
    job = re.sub(r"[^0-9]", "", os.environ.get("JOBID", ""))
    status = os.environ.get("STATUS", "").strip()
    workflow = re.sub(r"[^0-9]", "", os.environ.get("WORKFLOW", ""))
    if workflow:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from hf_sessions import find
        loaded = find(workflow)
        if not loaded:
            print("<span class='text-muted'>This session has ended; its answers are under My runs.</span>")
            return
        job_dir, job, status = os.path.dirname(os.path.dirname(loaded["dir"])), loaded["job"], "RUNNING"
    if not job_dir.startswith("/"):
        print("NONE" if what == "state" else "")
        return
    session = read(os.path.join(job_dir, "session", job, "state.json")) if job else {}
    state = view(job_dir, session, status)
    if what == "state":
        print(state)
        return

    out = []
    if session:
        color, label, text = status_line(session, state)
        out.append("<div style='margin-bottom:8px'><span class='badge bg-%s'>%s</span> "
                   "<span class='text-muted'>%s</span></div>" % (color, esc(label), esc(text)))
    results = os.path.join(job_dir, "results")
    runs = run_folders(results)
    for i, name in enumerate(runs[:MAX_RUNS]):
        out.append(block(name, os.path.join(results, name), i == 0))
    if len(runs) > MAX_RUNS:
        out.append("<div class='text-muted'>%d earlier runs in the results folder</div>" % (len(runs) - MAX_RUNS))
    if not runs and os.path.isfile(os.path.join(results, "results.json")):
        out.append(block("results", results, True))
    sys.stdout.buffer.write(("\n".join(out) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
