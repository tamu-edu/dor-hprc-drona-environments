#!/usr/bin/env python3
"""Manage page of AlphaFold-Batch, from the files run_batch.py keeps up to date in the workflow directory.

  batch_manage.py left         hidden field: "wait" while a new batch is in the queue (no cards yet), "yes" when the job
                               ended and predictions are not finished or failed (Continue card), else "no"
  batch_manage.py progress     HTML: counts, bar, time left, what failed and why
  batch_manage.py table        JSON rows of the finished predictions, best first (dynamicTable)
  batch_manage.py structure    JSON for af3_viewer.js: the prediction chosen in the table, else the best one
  batch_manage.py downloads    HTML: links to results.zip, results.csv and the output folder

Environment: LOCATION (workflow directory), STATUS (drona_workflow_status), PREDICTION (structure).
Python 3.6 compatible, standard library only.
"""
import html
import json
import os
import re
import sys
import time
from urllib.parse import quote

FILES_URL = "/pun/sys/dashboard/files/fs"
MAX_MATRIX = 500      # the heatmap is about 450 pixels wide
GREY = "color:#64748b;font-size:0.85em"


def location():
    value = os.environ.get("LOCATION", "").strip()
    found = re.search(r">(/[^<]+)<", value)
    return found.group(1) if found else value


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


ROOT = location()
BATCH = read_json(os.path.join(ROOT, ".drona", "batch_status.json")) or {}
ITEMS = BATCH.get("items") or []
DONE = [i for i in ITEMS if i["state"] == "done"]      # best first
FAILED = [i for i in ITEMS if i["state"] == "failed"]
STATUS = os.environ.get("STATUS", "").strip()
ENDED = STATUS == "DONE"


def left():
    if STATUS == "PENDING" and not ITEMS:      # a continued batch has items: its results stay visible in the queue
        print("wait")
    else:
        print("yes" if ENDED and (not ITEMS or len(DONE) < len(ITEMS)) else "no")


def duration(seconds):
    minutes = int(seconds // 60)
    return "%d min" % max(1, minutes) if minutes < 90 else "%d h %02d min" % (minutes // 60, minutes % 60)


def time_left():
    """From the predictions of this job so far: their seconds per unit of work, on what is left."""
    timed = [i for i in DONE if i.get("seconds")]
    todo = [i for i in ITEMS if i["state"] in ("waiting", "searching", "predicting")]
    if not todo or len(timed) < 3 or not sum(i["cost"] for i in timed):
        return ""
    rate = sum(i["seconds"] for i in timed) / sum(i["cost"] for i in timed)
    return "about %s of predictions left" % duration(rate * sum(i["cost"] for i in todo) / max(1, BATCH.get("gpus") or 1))


def progress():
    if not ITEMS:
        print("<div style='%s'>%s</div>" % (GREY, "The job ended before the batch started; see the logs below." if ENDED
                                            else "The batch has not started yet."))
        return
    count = {}
    for i in ITEMS:
        count[i["state"]] = count.get(i["state"], 0) + 1
    total = len(ITEMS)
    parts = [("done", "done", "#2f9e44"), ("predicting", "being predicted", "#1971c2"),
             ("searching", "being searched", "#74c0fc"), ("waiting", "waiting", "#dee2e6"), ("failed", "failed", "#e03131")]
    if ENDED:      # the job is gone, so nothing is being done
        unfinished = sum(count.pop(s, 0) for s in ("predicting", "searching", "waiting"))
        count["waiting"] = unfinished
        parts = [("done", "done", "#2f9e44"), ("waiting", "not finished", "#adb5bd"), ("failed", "failed", "#e03131")]
    bar = "".join("<div style='width:%.2f%%;background:%s'></div>" % (100.0 * count[s] / total, colour)
                  for s, _, colour in parts if count.get(s))
    legend = " ".join("<span style='margin-right:14px;white-space:nowrap'><span style='color:%s'>&#9679;</span> "
                      "<b>%d</b> %s</span>" % (colour, count[s], text) for s, text, colour in parts if count.get(s))
    print("<div style='display:flex;height:14px;border-radius:7px;overflow:hidden;background:#f1f3f5'>%s</div>" % bar)
    print("<div style='margin-top:6px'>%s<span style='%s'>of %d predictions</span></div>" % (legend, GREY, total))
    facts = ["%d GPU%s" % (BATCH.get("gpus") or 1, "" if BATCH.get("gpus") == 1 else "s")]
    if ENDED:
        facts.append("last change " + time.strftime("%Y-%m-%d %H:%M", time.localtime(BATCH.get("updated", 0))))
    else:
        facts.append("running for " + duration(time.time() - BATCH.get("started", time.time())))
        facts += [t for t in [time_left()] if t]
    print("<div style='%s;margin-top:4px'>%s</div>" % (GREY, " &middot; ".join(facts)))
    if FAILED:
        rows = "".join("<tr><td style='padding:2px 12px 2px 0;font-weight:600;vertical-align:top'>%s</td><td>%s</td></tr>"
                       % (html.escape(i["name"]), html.escape(i.get("error") or "")) for i in FAILED[:100])
        more = "<div>... and %d more</div>" % (len(FAILED) - 100) if len(FAILED) > 100 else ""
        print("<details style='margin-top:8px'%s><summary style='cursor:pointer;color:#c92a2a'>%d failed: why</summary>"
              "<table style='font-size:0.85em;margin-top:4px'>%s</table>%s</details>"
              % (" open" if len(FAILED) <= 5 else "", len(FAILED), rows, more))


def table():
    target = bool(BATCH.get("target"))
    columns = [{"title": "Rank", "align": "right", "width": "70px"}, {"title": "Name"}]
    keys = ["iptm", "ptm", "ranking_score"]
    titles = ["ipTM", "pTM", "Score"]
    if target:
        keys.insert(0, "target_iptm")
        titles.insert(0, "Target ipTM")
    columns += [{"title": t, "align": "right", "width": "120px" if t.startswith("Target") else "90px"} for t in titles]
    columns += [{"title": "Residues", "align": "right", "width": "100px"}, {"title": "Clash", "width": "80px"}]
    rows = [{"value": i["name"], "label": [rank, i["name"]] + [i.get(k) for k in keys]
             + [i["residues"], "yes" if i.get("has_clash") else ""]} for rank, i in enumerate(DONE, 1)]
    print(json.dumps({"columns": columns, "rows": rows}))


# --------------------------------------------------------------------------- structure

def ca_plddt(cif):
    """pLDDT per residue: the B-factor of the CA atoms."""
    columns, found, seen = [], [], set()
    for line in cif.splitlines():
        if line.startswith("_atom_site."):
            columns.append(line.split(".", 1)[1].strip())
        elif columns and line.startswith(("ATOM", "HETATM")):
            row = dict(zip(columns, line.split()))
            key = (row.get("label_asym_id"), row.get("label_seq_id"))
            if row.get("label_atom_id") == "CA" and key[1] not in (".", "?") and key not in seen:
                seen.add(key)
                found.append(round(float(row["B_iso_or_equiv"]), 2))
    return found


def shrink(matrix):
    """(rows, first residue of every block or None, block size): the highest error of every block."""
    step = max(1, -(-len(matrix) // MAX_MATRIX))
    if step == 1:
        return matrix, None, 1
    starts = list(range(0, len(matrix), step))
    rows = [[max(max(row[c:c + step]) for row in matrix[r:r + step]) for c in starts] for r in starts]
    return rows, [s + 1 for s in starts], step


def structure():
    name = os.path.basename(os.environ.get("PREDICTION", "").strip())
    if name not in [i["name"] for i in DONE]:
        name = DONE[0]["name"] if DONE else ""
    if not name:
        print(json.dumps({"error": "No finished prediction yet"}))
        return
    folder = os.path.join(ROOT, "output", name)
    keys = sorted((int(m.group(1)), int(m.group(2))) for m in
                  (re.match(r"seed-(\d+)_sample-(\d+)$", d) for d in os.listdir(folder)) if m)
    samples = []
    for seed, sample in keys:
        base = os.path.join(folder, "seed-%d_sample-%d" % (seed, sample), "%s_seed-%d_sample-%d_" % (name, seed, sample))
        scores = read_json(base + "summary_confidences.json") or {}
        samples.append((scores.get("ranking_score") or -1e9, seed, sample, base, scores))
    samples = sorted(samples, key=lambda s: (-s[0], s[1], s[2]))[:5]      # with many seeds: the five best
    if not samples:
        print(json.dumps({"error": "No structures in " + folder}))
        return
    cifs, out = {}, []
    for number, (_, seed, sample, base, scores) in enumerate(samples):
        try:
            with open(base + "model.cif", errors="replace") as f:
                cif = f.read()
        except OSError:
            cif = ""
        if cif:
            cifs["sample_%d" % number] = cif
        out.append({"idx": number, "label": "%s seed %d sample %d" % (name, seed, sample), "plddt": ca_plddt(cif),
                    "ranking_score": scores.get("ranking_score"), "ptm": scores.get("ptm"), "iptm": scores.get("iptm")})
    pae = (read_json(samples[0][3] + "confidences.json") or {}).get("pae") or []
    matrix, axis, step = shrink(pae)
    best = out[0]
    print(json.dumps({
        "data_type": "pae", "matrix_label": "Predicted Aligned Error (Å)", "matrix": matrix, "matrix_axis": axis,
        "matrix_step": step, "matrix_max": round(max(map(max, pae)), 1) if pae else 31.75,
        "structure_encoding": "text", "best_sample": 0, "n_residues": len(pae) or len(best["plddt"]), "cifs": cifs,
        "samples": out, "ranking_score": best["ranking_score"], "ptm": best["ptm"], "iptm": best["iptm"]}))


def downloads():
    lines = []
    for name, text in (("results.zip", "best model and scores of every prediction"), ("results.csv", "the table")):
        path = os.path.join(ROOT, name)
        if os.path.isfile(path) and DONE:
            stat = os.stat(path)
            lines.append("<div style='margin:2px 0'><a href='%s?download=%d' target='_blank' rel='noopener noreferrer' "
                         "style='font-weight:600'>&#11015; %s</a> <span style='%s'>%s &middot; %.1f MB &middot; %s</span></div>"
                         % (html.escape(FILES_URL + quote(path)), time.time(), name, GREY, text, stat.st_size / 1e6,
                            time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))))
    if not lines:
        print("<div style='%s'>Nothing to download yet.</div>" % GREY)
        return
    lines.append("<div style='margin:2px 0'><a href='%s' target='_blank' rel='noopener noreferrer'>&#128193; output</a> "
                 "<span style='%s'>all files, one folder per prediction</span></div>"
                 % (html.escape(FILES_URL + quote(os.path.join(ROOT, "output"))), GREY))
    if not os.path.isfile(os.path.join(ROOT, "results.zip")):
        lines.append("<div style='%s'>results.zip is made when the job ends by itself.</div>" % GREY)
    print("".join(lines))


if __name__ == "__main__":
    {"left": left, "progress": progress, "table": table, "structure": structure, "downloads": downloads}[sys.argv[1]]()
