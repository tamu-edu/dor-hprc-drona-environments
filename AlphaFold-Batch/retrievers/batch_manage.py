#!/usr/bin/env python3
"""Manage page of AlphaFold-Batch, from the files run_batch.py keeps up to date in the workflow directory.

  batch_manage.py left         hidden field: "wait" while a new batch is in the queue (no cards yet), "yes" when the job
                               ended and predictions are not finished or failed (Continue card), else "no"
  batch_manage.py progress     HTML: counts, bar, time left, what failed and why
  batch_manage.py summary      HTML: how many are high, grey zone or low; scores of the prediction chosen in the table
  batch_manage.py table        JSON rows of the finished predictions, best first (dynamicTable)
  batch_manage.py structure    JSON for af3_viewer.js: the prediction chosen in the table, else the best one
  batch_manage.py downloads    HTML: links to results.zip, results.csv and the output folder
  batch_manage.py cleanup      HTML: what clean_batch.py would remove, or when it did

Environment: LOCATION (workflow directory), STATUS (drona_workflow_status), PREDICTION (summary, structure).
Python 3.6 compatible, standard library only.
"""
import html
import json
import os
import re
import sys
import time
from urllib.parse import quote

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import clean_batch  # noqa: E402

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


# --------------------------------------------------------------------------- summary

def tm_band(value):
    """pTM and ipTM, as in the AlphaFold environment (AlphaFold 3 guidance)."""
    return ("high", "#0053D6") if value > 0.8 else ("grey zone", "#b58900") if value >= 0.6 else ("low", "#e0662f")


def plddt_band(value):
    return (("very high", "#0053D6") if value >= 90 else ("confident", "#3b9ae1") if value >= 70
            else ("low", "#b58900") if value >= 50 else ("very low", "#e0662f"))


def metric(label, value, form, band=None, hint=""):
    if value is None:
        return ""
    word, colour = band(value) if band else ("", "#0f172a")
    return ("<div title='%s' style='min-width:7.5rem;padding:6px 10px;border:1px solid #e2e8f0;border-radius:8px;"
            "background:#fff'><div style='font-size:0.72em;color:#64748b;text-transform:uppercase;letter-spacing:0.04em'>"
            "%s</div><div style='font-size:1.25em;font-weight:600;color:%s'>%s</div>"
            "<div style='font-size:0.75em;color:%s'>%s</div></div>"
            % (html.escape(hint, quote=True), label, colour, form % value, colour, word))


def main_score(item):
    """(label, value) of the score that says most about this prediction."""
    for key, label in (("target_iptm", "target ipTM"), ("iptm", "ipTM"), ("ptm", "pTM")):
        if item.get(key) is not None:
            return label, item[key]
    return "", None


def chosen():
    """The prediction chosen in the table, else the best one; None when nothing is finished."""
    name = os.path.basename(os.environ.get("PREDICTION", "").strip())
    return next((i for i in DONE if i["name"] == name), DONE[0] if DONE else None)


def summary():
    item = chosen()
    if not item:
        print("<div style='%s'>No finished predictions yet.</div>" % GREY)
        return
    scores = [main_score(i) for i in DONE]
    bands = [tm_band(v) for _, v in scores if v is not None]
    counts = " ".join("<span style='margin-right:14px;white-space:nowrap'><span style='color:%s'>&#9679;</span> "
                      "<b>%d</b> %s</span>" % (colour, bands.count((word, colour)), word)
                      for word, colour in (tm_band(1), tm_band(0.7), tm_band(0)))
    labels = [l for l in ("target ipTM", "ipTM", "pTM") if l in [s[0] for s in scores]]
    by = {"target ipTM": "target ipTM", "ipTM": "ipTM (complexes)", "pTM": "pTM (single chains)"}
    by = labels[0] if len(labels) == 1 else " or ".join(by[l] for l in labels)
    print("<div>%s<span style='%s'>by %s: high above 0.8, low below 0.6</span></div>" % (counts, GREY, by))
    facts = ["%d of %d predictions finished" % (len(DONE), len(ITEMS))]
    clashes = sum(bool(i.get("has_clash")) for i in DONE)
    if clashes:
        facts.append("<span style='color:#e0662f'>%d with clashing chains</span>" % clashes)
    if BATCH.get("target") and len(bands) and not any(b[0] != "low" for b in bands):
        facts.append("no protein has a confident interface with the target")
    print("<div style='%s;margin-top:2px'>%s</div>" % (GREY, " &middot; ".join(facts)))

    atoms = (read_json(os.path.join(ROOT, "output", item["name"], item["name"] + "_confidences.json")) or {}).get(
        "atom_plddts") or []
    print("<div style='margin:10px 0 6px;padding-top:8px;border-top:1px solid #e2e8f0'><b>%s</b> &middot; rank %d of %d "
          "&middot; %d residues</div>"
          % (html.escape(item["name"]), DONE.index(item) + 1, len(DONE), item["residues"]))
    print("<div style='display:flex;flex-wrap:wrap;gap:8px'>%s</div>" % "".join([
        metric("Target ipTM", item.get("target_iptm"), "%.2f", tm_band,
               "Confidence in how the target and the protein fit together"),
        metric("ipTM", item.get("iptm"), "%.2f", tm_band, "Confidence in the relative position of the chains"),
        metric("pTM", item.get("ptm"), "%.2f", tm_band, "Confidence in the overall structure"),
        metric("Mean pLDDT", sum(atoms) / len(atoms) if atoms else None, "%.1f", plddt_band,
               "Average confidence per atom of the best model (0-100)"),
        metric("Ranking score", item.get("ranking_score"), "%.2f", None, "AlphaFold 3 ranking score of the best model"),
        metric("Disordered", item.get("fraction_disordered"), "%.2f", None,
               "Fraction of the structure predicted as disordered")]))
    if item.get("has_clash"):
        print("<div style='margin-top:6px;color:#e0662f;font-size:0.85em'>The best model has clashing chains.</div>")
    if len(DONE) > 1:
        print("<div style='%s;margin-top:6px'>Click a row in the ranking for the scores of another prediction.</div>" % GREY)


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
    item = chosen()
    if not item:
        print(json.dumps({"error": "No finished prediction yet"}))
        return
    name = item["name"]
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


def cleanup():
    found, before = clean_batch.targets(ROOT), clean_batch.cleaned(ROOT)
    if found:
        text = ("<b>%.1f MB</b> of search results (alignments and templates, *_data.json) of %d finished prediction%s. Tick "
                "<b>Remove search results</b>, click Generate to check, then Run. Structures, scores and downloads are kept; "
                "failed and unfinished predictions keep their search, so the batch can still be continued."
                % (sum(s for _, s in found) / 1e6, len(found), "" if len(found) == 1 else "s"))
    elif before:
        text = ("Search results removed on %s (%.1f MB freed). Structures, scores and downloads are kept."
                % (html.escape(str(before.get("date", "?"))), (before.get("bytes") or 0) / 1e6))
    else:
        text = "No search results of finished predictions to remove."
    print("<div style='%s'>%s</div>" % (GREY, text))


if __name__ == "__main__":
    {"left": left, "progress": progress, "summary": summary, "table": table, "structure": structure,
     "downloads": downloads, "cleanup": cleanup}[sys.argv[1]]()
