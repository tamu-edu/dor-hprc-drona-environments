#!/usr/bin/env python3
"""The first three rows of the training data, as an HTML table (Python 3.6+, standard library only).

SOURCE  downloads (LOCAL: folder of a recorded download), hub (REPO: org/name) or file (FILE: path)
SUBSET, SPLIT  for the first two; empty: the default subset, train

Hub datasets and downloads are read from the Hub's dataset viewer, anonymously; a file is read from disk, only its start.
"""
import csv
import itertools
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from hf_hub import CARD, ORANGE, dataset_schema, default_subset, env, esc, load_records

ROWS = 3
CELL = 300            # characters shown per cell
COLUMNS = 8
BUDGET = 8            # seconds for all Hub requests; Drona stops a retriever after 10 by default
HEAD = 1024 * 1024    # bytes read of a JSON file or of one line


class Problem(Exception):
    """Why there are no rows, as text for the user."""


# --------------------------------------------------------------------------- rows

def viewer(what, timeout, **params):
    url = "https://datasets-server.huggingface.co/%s?%s" % (what, urllib.parse.urlencode(params))
    req = urllib.request.Request(url, headers={"User-Agent": "drona-huggingface-env"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def hub_rows(repo, subset, split):
    """(rows, columns, where) of a Hub dataset."""
    end = time.time() + BUDGET
    schema = dataset_schema(repo, timeout=BUDGET / 2)
    if not schema:
        raise Problem("The Hub shows no rows of %s (private, gated, or without a dataset viewer)." % repo)
    if subset and subset not in schema:
        raise Problem("%s has no subset %s. Subsets: %s." % (repo, subset, ", ".join(list(schema)[:12])))
    subset = default_subset(schema, subset)
    splits = schema[subset]["splits"]
    split = split or "train"
    if splits and split not in splits:
        raise Problem("%s has no split %s. Splits: %s." % (repo, split, ", ".join(splits)))
    try:
        data = viewer("rows", max(end - time.time(), 1), dataset=repo, config=subset, split=split, offset=0, length=ROWS)
    except (urllib.error.URLError, OSError, ValueError):
        raise Problem("The Hub shows no rows of %s at the moment." % repo)
    classes = {f["name"]: f["type"]["names"] for f in data.get("features", [])
               if isinstance(f.get("type"), dict) and f["type"].get("_type") == "ClassLabel" and f["type"].get("names")}
    rows = []
    for item in data.get("rows", [])[:ROWS]:
        row = item.get("row", {})
        for name, names in classes.items():          # a class is a number in the data
            value = row.get(name)
            if isinstance(value, int) and 0 <= value < len(names) and names[value] != str(value):
                row[name] = "%d (%s)" % (value, names[value])
        rows.append(row)
    return rows, [f["name"] for f in data.get("features", [])], "%s · subset %s · split %s" % (repo, subset, split)


def json_array(text):
    """The first objects of a JSON list of which only the start was read."""
    decoder, rows = json.JSONDecoder(), []
    pos = text.index("[") + 1
    while len(rows) < ROWS:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] == "]":
            break
        try:
            row, pos = decoder.raw_decode(text, pos)
        except ValueError:
            if rows and len(text) >= HEAD:           # cut off in the middle of a row
                break
            raise
        rows.append(row)
    return rows


def file_rows(path):
    """(rows, columns, where) of a data file."""
    real = os.path.expanduser(os.path.expandvars(path))
    ext = os.path.splitext(real)[1].lower()
    name = os.path.basename(real)
    if ext == ".parquet":
        raise Problem("Rows of a Parquet file are not shown here; the job reads it.")
    try:
        with open(real, encoding="utf-8-sig", errors="replace", newline="") as fh:
            if ext in (".csv", ".tsv"):
                lines = iter(lambda: fh.readline(HEAD), "")
                reader = csv.reader(lines, delimiter="\t" if ext == ".tsv" else ",")
                columns = next(reader, [])
                rows = [dict(zip(columns, r)) for r in itertools.islice((r for r in reader if r), ROWS)]
                return rows, columns, name
            if ext in (".jsonl", ".json"):
                text = fh.read(HEAD).lstrip()
                if text.startswith("["):
                    rows = json_array(text)
                else:
                    fh.seek(0)
                    lines = (l for l in iter(lambda: fh.readline(HEAD), "") if l.strip())
                    rows = [json.loads(l) for l in itertools.islice(lines, ROWS)]
            elif ext == ".txt":
                lines = (l.strip() for l in iter(lambda: fh.readline(HEAD), ""))
                rows = [{"text": l} for l in itertools.islice((l for l in lines if l), ROWS)]
            else:
                raise Problem("%s is not a .jsonl, .json, .csv, .tsv, .parquet or .txt file." % name)
    except OSError as exc:
        raise Problem("Cannot read %s: %s." % (path, exc.strerror))
    except (ValueError, csv.Error) as exc:
        raise Problem("The first rows of %s cannot be read: %s." % (name, exc))
    if not all(isinstance(r, dict) for r in rows):
        raise Problem("The rows of %s have no column names; each one must look like {\"prompt\": \"...\", "
                      "\"response\": \"...\"}." % name)
    columns = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    return rows, columns, name


# --------------------------------------------------------------------------- table

def cell(value):
    if value is None or value == "":
        return "<span style='color:#adb5bd'>empty</span>"
    if isinstance(value, dict) and str(value.get("src", "")).startswith("http"):
        return "<span style='color:#6c757d'>(image or other media)</span>"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return esc(text[:CELL]) + ("<span style='color:#6c757d'> …</span>" if len(text) > CELL else "")


def table(rows, columns, where):
    shown = columns[:COLUMNS]
    th = "text-align:left;padding:4px 8px;border-bottom:2px solid #f3e2a8;font-weight:600;white-space:nowrap"
    td = ("text-align:left;vertical-align:top;padding:4px 8px;border-bottom:1px solid #f1f3f5;min-width:80px;"
          "max-width:420px;white-space:pre-wrap;overflow-wrap:anywhere")
    head = "".join("<th style='%s'>%s</th>" % (th, esc(c)) for c in shown)
    body = "".join("<tr>%s</tr>" % "".join("<td style='%s'>%s</td>" % (td, cell(r.get(c))) for c in shown) for r in rows)
    more = len(columns) - len(shown)
    count = "First row" if len(rows) == 1 else "First %d rows" % len(rows)
    return ("<div style='%s'><div style='margin-bottom:4px'><b>%s</b> <span style='color:#6c757d;font-size:0.9em'>%s%s"
            "</span></div><div style='overflow-x:auto;max-height:320px;overflow-y:auto'>"
            "<table style='border-collapse:collapse;font-size:0.85em'><tr>%s</tr>%s</table></div></div>"
            % (CARD, count, esc(where), " · %d more columns" % more if more > 0 else "", head, body))


def main():
    source = env("SOURCE") or "downloads"
    subset, split = env("SUBSET"), env("SPLIT")
    try:
        if source == "file":
            if not env("FILE"):
                return
            rows, columns, where = file_rows(env("FILE"))
        else:
            repo = env("REPO")
            if source == "downloads":
                record = next((i for i in load_records("dataset") if env("LOCAL") and i.get("path") == env("LOCAL")), {})
                repo = record.get("repo_id", "")
            if not repo:
                return
            rows, columns, where = hub_rows(repo, subset, split)
            if source == "downloads":
                where += " · from the Hub's current version, not your copy"
        if not rows:
            raise Problem("%s has no rows." % where)
        print(table(rows, columns, where))
    except Problem as exc:
        print("<div style='%s'>%s</div>" % (CARD.replace(ORANGE, "#adb5bd"), esc(exc)))


if __name__ == "__main__":
    main()
