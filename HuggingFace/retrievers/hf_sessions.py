#!/usr/bin/env python3
"""Model sessions (inference jobs that keep their model loaded) and the list of runs (Python 3.6+).

    hf_sessions.py how        JSON options of "How to run": once, session, and loaded when a model is loaded
    hf_sessions.py loaded     JSON options (value: workflow id) of the models that take prompts now
    hf_sessions.py waiting    HTML: sessions that are not loaded yet
    hf_sessions.py runs       JSON rows of the My runs table

A session is found through Drona's workflow records: config.json in the workflow's folder has "session", and
session/<job id>/state.json (written by hf_infer.py) says what it does. The scheduler has the last word, because a
killed job cannot write that it ended.
"""
import html
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_hub import load_records   # noqa: E402

MAX_RECORDS = 60     # newest workflows looked at for sessions


def _runtime(*names):
    """Import modules of Drona's runtime library. Retrievers get DRONA_RUNTIME_DIR; in a preview (utils.py, inside the
    Drona app) it is found through the library that is already loaded."""
    runtime = os.environ.get("DRONA_RUNTIME_DIR")
    if not runtime:
        import drona_runtime_utils
        runtime = os.path.dirname(os.path.dirname(os.path.abspath(drona_runtime_utils.__file__)))
    for path in (runtime, os.path.join(runtime, "db_access")):
        if path not in sys.path:
            sys.path.append(path)
    return [__import__(n) for n in names]


def read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def records(limit=None):
    db, = _runtime("drona_db_retriever")
    env = os.environ.get("DRONA_ENV_NAME") or os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return db.list_records_by_env(env, limit=limit)


def job_ids(record):
    meta = record.get("runtime_meta")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta or "{}")
        except ValueError:
            meta = {}
    return [str(j["id"]) for j in (meta or {}).get("jobinfo") or [] if isinstance(j, dict) and j.get("id")]


def model_name(path):
    """org/name of a downloaded model, else the last folder names."""
    real = os.path.expandvars(path or "").rstrip("/")
    for item in load_records("model"):
        if item.get("path", "").rstrip("/") == real:
            return item.get("repo_id") or real
    return "/".join(real.split("/")[-2:]) or "?"


def sessions():
    """Sessions that are not over: [{"workflow", "name", "job", "dir", "model", "phase", "state"}], newest first.
    phase: "open" (takes prompts, also while loading), "starting" or "pending"."""
    found = []
    for r in records(MAX_RECORDS):
        folder = r.get("location") or ""
        config = read(os.path.join(folder, "config.json"))
        if not config.get("session"):
            continue
        for job in job_ids(r):
            path = os.path.join(folder, "session", job)
            state = read(os.path.join(path, "state.json"))
            if state.get("state") != "ended":
                found.append({"workflow": str(r["drona_id"]), "name": r.get("name") or "", "job": job, "dir": path,
                              "model": model_name(config.get("model")), "state": state})
    if not found:
        return []
    scheduler, = _runtime("drona_scheduler")
    jobs = scheduler.current().job_states([s["job"] for s in found])
    out = []
    for s in found:
        job = jobs.get(s["job"], {}).get("state", "")
        if not job:                                  # the scheduler does not answer: go by the session's own file
            try:
                job = "RUNNING" if int(s["state"].get("job_end") or 0) > time.time() else ""
            except ValueError:
                job = ""
        if job == "RUNNING":
            s["phase"] = "open" if s["state"] else "starting"
        elif job in ("PENDING", "CONFIGURING"):
            s["phase"] = "pending"
        else:
            continue
        out.append(s)
    return out


def find(workflow):
    """The open session of a workflow, or None."""
    return next((s for s in sessions() if s["workflow"] == str(workflow) and s["phase"] == "open"), None)


def clock(value):
    try:
        return time.strftime("%H:%M", time.localtime(int(value)))
    except (TypeError, ValueError):
        return "?"


def doing(s):
    state = s["state"].get("state")
    if state == "loading":
        return "loading"
    if state == "busy":
        return "answering"
    return "ready until %s" % clock(s["state"].get("idle_until"))


def how():
    options = [{"value": "once", "label": "🏁 Run once", "detail": "A job that answers and ends"},
               {"value": "session", "label": "🔁 Start a model session", "detail": "The model stays loaded for more prompts"}]
    loaded = [s for s in sessions() if s["phase"] == "open"]
    if loaded:
        detail = "%s, %s" % (loaded[0]["model"], doing(loaded[0])) if len(loaded) == 1 else "%d models" % len(loaded)
        options.append({"value": "loaded", "label": "💬 Use a loaded model", "detail": detail})
    return options


def loaded_options():
    return [{"value": s["workflow"], "label": "%s  ·  %s  ·  job %s" % (s["model"], doing(s), s["job"])}
            for s in sessions() if s["phase"] == "open"]


def waiting():
    lines = []
    for s in sessions():
        if s["phase"] == "open":
            continue
        what = "waits in the queue" if s["phase"] == "pending" else "is starting"
        lines.append("<div style='background:#fff8e1;border:1px solid #ffe082;border-radius:8px;padding:6px 12px;"
                     "margin:2px 0 6px 0;color:#6d5200'>⏳ <b>%s</b> %s (job %s). When it is loaded, <b>Use a loaded "
                     "model</b> appears above.</div>" % (html.escape(s["model"]), what, html.escape(s["job"])))
    return "".join(lines)


# --------------------------------------------------------------------------- My runs

def _choice(form, *names):
    for name in names:
        value = form.get(name)
        if isinstance(value, dict):
            value = value.get("value")
        if value:
            return str(value)
    return ""


def describe(form):
    """(task, model or dataset) of a run from its saved form."""
    mode = form.get("drona_create_manage_mode")
    task = form.get("hf_workflow") if mode == "create" else mode    # "create": runs from the earlier layout
    if task == "download":
        return "Download", _choice(form, "hf_model_id", "hf_dataset_id")
    local = _choice(form, "hf_local_model", "hf_model_folder")
    model = _choice(form, "hf_infer_model") or (model_name(local) if local else "")
    if task == "finetune":
        return "Fine-tune", model
    if task == "inference":
        session = "session" in (form.get("hf_how"), form.get("hf_run_mode"))
        return ("Model session" if session else "Run once"), model
    return "", model


def runs():
    rows = []
    for r in records():
        params = r.get("env_params")
        if isinstance(params, str):
            try:
                params = json.loads(params or "{}")
            except ValueError:
                params = {}
        task, what = describe((params or {}).get("form_data") or {})
        rows.append({"value": str(r["drona_id"]),
                     "label": [r.get("name") or "", task, what, str(r.get("start_time") or "")[:16].replace("T", " ")]})
    return {"columns": ["Name", "Task", "Model or dataset", "Started"], "rows": rows}


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    commands = {"how": how, "loaded": loaded_options, "waiting": waiting, "runs": runs}
    if cmd not in commands:
        sys.exit(__doc__)
    out = commands[cmd]()
    if not isinstance(out, str):
        out = json.dumps(out)
    sys.stdout.buffer.write((out + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
