#!/usr/bin/env python3
"""Hugging Face Hub retrievers of the HuggingFace environment (Python 3.6+, standard library only).

    hf_hub.py search model|dataset      JSON options for the autocompleteSelect search (SEARCH_QUERY)
    hf_hub.py card model|dataset        HTML card of the chosen repo (REPO)
    hf_hub.py downloads                 HTML list of the user's downloads (~/.drona/huggingface/*.json)
    hf_hub.py options model|dataset     JSON options (value: folder) of the downloads, for a dropdown

The model card takes WORKFLOW too: for inference it says whether the job downloads the model first.

The Hub is queried anonymously from the web node; a login token is never sent or read here.
"""
import functools
import html
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from site_config import (BIG_DOWNLOAD_GB, default_folder, kept_size, load_site, restricted,   # noqa: E402
                         skipped_weights)

HUB = "https://huggingface.co"
TIMEOUT = 8
RECORDS_DIR = os.path.join(os.path.expanduser("~"), ".drona", "huggingface")
KINDS = {"model": ("models", "models.json"), "dataset": ("datasets", "datasets.json")}

# Look of the cards: Hugging Face yellow/orange, soft chips.
YELLOW = "#FFD21E"
ORANGE = "#FF9D00"
CARD = ("border:1px solid #f3e2a8;border-left:4px solid %s;border-radius:8px;padding:10px 14px;"
        "background:linear-gradient(90deg,#fffbea 0%%,#ffffff 70%%);margin:4px 0 8px 0;" % ORANGE)
CHIP = ("display:inline-block;padding:1px 8px;margin:2px 4px 2px 0;border-radius:10px;font-size:0.8em;"
        "background:%s;color:%s;border:1px solid %s;")
CHIP_COLORS = {
    "task": ("#e3f2fd", "#1565c0", "#bbdefb"),
    "lib": ("#f3e5f5", "#7b1fa2", "#e1bee7"),
    "license": ("#e8f5e9", "#2e7d32", "#c8e6c9"),
    "stat": ("#fff8e1", "#8d6e00", "#ffe082"),
    "warn": ("#fff3e0", "#e65100", "#ffcc80"),
    "ok": ("#e8f5e9", "#2e7d32", "#c8e6c9"),
    "muted": ("#f1f3f5", "#495057", "#dee2e6"),
}


def esc(text):
    return html.escape(str(text), quote=True)


def chip(text, kind="muted"):
    return "<span style='%s'>%s</span>" % (CHIP % CHIP_COLORS[kind], esc(text))


def human_count(n):
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "?"
    for unit in ("", "k", "M", "B"):
        if abs(n) < 1000:
            return ("%d%s" % (n, unit)) if unit == "" else ("%.1f%s" % (n, unit)).replace(".0", "")
        n /= 1000.0
    return "%.1fT" % n


def human_size(n):
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return ("%.0f %s" if unit in ("B", "KB") else "%.1f %s") % (n, unit)
        n /= 1024.0
    return "%.1f PB" % n


def hub_get(path, params=None):
    url = HUB + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={"User-Agent": "drona-huggingface-env"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def env(name):
    """A retriever parameter; empty for unset or an unreplaced $field."""
    value = os.environ.get(name, "").strip()
    return "" if value.startswith("$") or value in ("undefined", "null") else value


def load_records(kind):
    """Downloads of one kind recorded by the download job: list of dicts, newest first."""
    path = os.path.join(RECORDS_DIR, KINDS[kind][1])
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    items = data.get("downloads", []) if isinstance(data, dict) else []
    return sorted((i for i in items if isinstance(i, dict)), key=lambda i: i.get("date", ""), reverse=True)


def token_present():
    path = os.environ.get("HF_TOKEN_PATH") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface",
                                                             "token")
    return os.path.isfile(path) and os.path.getsize(path) > 0


def local_copy(kind, repo):
    """Folder of an existing download of the repo (newest first), or ""."""
    for i in load_records(kind):
        if i.get("repo_id") == repo and os.path.isdir(i.get("path", "")) and os.listdir(i["path"]):
            return i["path"]
    return ""


@functools.lru_cache(maxsize=None)   # Generate asks more than once; the module is loaded anew per preview
def repo_info(kind, repo, revision=""):
    """Hub metadata of a repo with file sizes (raises urllib errors)."""
    path = "/api/%s/%s" % (KINDS[kind][0], urllib.parse.quote(repo, safe="/"))
    if revision:
        path += "/revision/" + urllib.parse.quote(revision, safe="")
    return hub_get(path, {"blobs": "true"})


def dataset_schema(repo, timeout=TIMEOUT):
    """{subset: {"columns": {name: type}, "splits": {name: rows}}} from the Hub's dataset viewer, or {} when
    it does not know the dataset (private, no viewer, unreachable)."""
    url = "https://datasets-server.huggingface.co/info?" + urllib.parse.urlencode({"dataset": repo})
    req = urllib.request.Request(url, headers={"User-Agent": "drona-huggingface-env"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            info = json.loads(resp.read().decode("utf-8")).get("dataset_info") or {}
    except (urllib.error.URLError, OSError, ValueError):
        return {}
    out = {}
    for subset, i in info.items():
        cols = {}
        for name, f in (i.get("features") or {}).items():
            if not isinstance(f, dict):
                cols[name] = "list"
            elif f.get("_type") == "ClassLabel":
                cols[name] = "classes: " + ", ".join(f.get("names", [])[:6]) + (" ..." if len(f.get("names", [])) > 6 else "")
            else:
                cols[name] = f.get("dtype") or f.get("_type", "?")
        out[subset] = {"columns": cols,
                       "splits": {k: v.get("num_examples", 0) for k, v in (i.get("splits") or {}).items()}}
    return out


def default_subset(schema, chosen=""):
    """Name of the chosen subset, or of the one that is used when none is."""
    return next((k for k in (chosen, "default", "plain_text") if k in schema), next(iter(schema)))


def schema_html(repo):
    """Subsets, splits and columns of a dataset as card lines ("" when unknown)."""
    schema = dataset_schema(repo)
    if not schema:
        return ""
    lines = []
    if len(schema) > 1:
        lines.append("<b>Subsets</b> %s" % " ".join(chip(k, "lib") for k in list(schema)[:12])
                     + (" ..." if len(schema) > 12 else ""))
    chosen = env("SUBSET")
    first = schema[default_subset(schema, chosen)]
    lines.append("<b>Splits</b> %s" % " ".join(chip("%s %s" % (k, human_count(v)), "stat")
                                                for k, v in first["splits"].items()))
    lines.append("<b>Columns</b> %s" % " ".join(chip("%s (%s)" % (k, v), "task") for k, v in first["columns"].items()))
    if len(schema) > 1 and chosen not in schema:
        lines.append("<span style='color:#6c757d'>Splits and columns of the subset %s; pick yours in the "
                     "Subset field.</span>" % esc(next(k for k, v in schema.items() if v is first)))
    return "".join("<div style='margin-top:4px;font-size:0.9em'>%s</div>" % l for l in lines)


# --------------------------------------------------------------------------- search

def search(kind):
    query = env("SEARCH_QUERY")
    local = {i.get("repo_id") for i in load_records(kind) if os.path.isdir(i.get("path", ""))}
    site = load_site()
    options = []
    try:
        results = hub_get("/api/" + KINDS[kind][0], {"search": query, "sort": "downloads", "direction": -1,
                                                     "limit": 50})
    except (urllib.error.URLError, OSError, ValueError) as exc:
        results = []
        options.append({"value": query, "label": "%s  (as typed; Hub search failed: %s)" % (query, exc)})
    for repo in results:
        rid = repo.get("id", "")
        if not rid:
            continue
        bits = ["⬇ " + human_count(repo.get("downloads", 0)), "♥ " + human_count(repo.get("likes", 0))]
        if repo.get("pipeline_tag"):
            bits.append(repo["pipeline_tag"])
        if repo.get("gated"):
            bits.append("\U0001F512 gated")
        if rid in local:
            bits.append("✅ downloaded")
        if restricted(rid, site):
            bits.insert(0, "\u26d4 not allowed here")
        options.append({"value": rid, "label": "%s  ·  %s" % (rid, "  ·  ".join(bits))})
    if "/" in query and not any(o["value"] == query for o in options):
        options.insert(0, {"value": query, "label": "%s  (as typed)" % query})
    print(json.dumps(options))


# --------------------------------------------------------------------------- repo card

def policy_banner(repo):
    """Red warning when the site's policy names the repo's developer (site file "restricted_models")."""
    site = load_site()
    hit = restricted(repo, site)
    if not hit:
        return ""
    policy = site["restricted_models"]
    developer, how = hit
    why = ("published by <b>%s</b>" % esc(developer) if how == "org" else
           "its name suggests a model by <b>%s</b> (or a copy or derivative of one)" % esc(developer))
    links = " \u00b7 ".join("<a href='%s' target='_blank' rel='noopener'>%s \u2197</a>"
                             % (esc(l.get("url", "")), esc(l.get("label", ""))) for l in policy.get("links", []))
    return ("<div style='border:1px solid #f5c2c7;border-left:4px solid #dc3545;border-radius:8px;background:#fff5f5;"
            "padding:8px 14px;margin:0 0 8px 0;color:#842029'><b>\u26d4 %s</b> \u2014 %s.<div style='margin-top:4px;"
            "font-size:0.9em'>%s</div>%s</div>"
            % (esc(policy.get("title", "Not allowed on this cluster")), why, esc(policy.get("message", "")),
               "<div style='margin-top:4px;font-size:0.85em'>%s</div>" % links if links else ""))


def card(kind):
    repo = env("REPO")
    noun = "model" if kind == "model" else "dataset"
    if not repo:
        examples = ("HuggingFaceTB/SmolLM2-360M-Instruct, meta-llama/Llama-3.2-1B, google-bert/bert-base-uncased"
                    if kind == "model" else "stanfordnlp/imdb, rajpurkar/squad, tatsu-lab/alpaca")
        print("<div style='%s'><span style='font-size:1.3em'>\U0001F50D</span> Search the Hub above by name, "
              "or type a full id like <code>org/name</code>. Popular %ss: %s.</div>"
              % (CARD, noun, esc(examples)))
        return
    try:
        info = repo_info(kind, repo)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            msg = ("No public %s <b>%s</b> on the Hub. Check the spelling; a private repo works only when you "
                   "are logged in (<code>hf auth login</code>) and have access." % (noun, esc(repo)))
        else:
            msg = "The Hub answered %s for <b>%s</b>." % (exc.code, esc(repo))
        print("<div style='%s'>⚠️ %s</div>" % (CARD.replace(ORANGE, "#dc3545"), msg))
        return
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print("<div style='%s'>\U0001F310 Could not reach the Hub (%s). The job can still try.</div>"
              % (CARD, esc(exc)))
        return

    card_data = info.get("cardData") or {}
    chips = []
    if info.get("pipeline_tag"):
        chips.append(chip(info["pipeline_tag"], "task"))
    if info.get("library_name"):
        chips.append(chip(info["library_name"], "lib"))
    lic = card_data.get("license") or next((t[8:] for t in info.get("tags", []) if t.startswith("license:")), "")
    if lic:
        chips.append(chip("license: %s" % (", ".join(lic) if isinstance(lic, list) else lic), "license"))
    chips.append(chip("⬇ %s / month" % human_count(info.get("downloads", 0)), "stat"))
    chips.append(chip("♥ %s" % human_count(info.get("likes", 0)), "stat"))
    params = (info.get("safetensors") or {}).get("total")
    if params:
        chips.append(chip("%s parameters" % human_count(params), "stat"))
    files = info.get("siblings") or []
    size = sum(f.get("size") or 0 for f in files)
    if size:
        chips.append(chip("\U0001F4E6 %s in %d files" % (human_size(size), len(files)), "muted"))

    notes = []
    if info.get("gated"):
        if token_present():
            notes.append(chip("\U0001F512 gated", "warn") + " Accept the terms on the Hub page with your account; "
                         "your login token is found, so the job will use it.")
        else:
            notes.append(chip("\U0001F512 gated", "warn") + " Accept the terms on the Hub page, then log in once "
                         "on the cluster: <code>hf auth login</code> (the job reads the saved token).")
    local = local_copy(kind, repo)
    if env("WORKFLOW") in ("inference", "finetune") and kind == "model":
        notes.append(inference_note(repo, files, local))
    elif local:
        notes.append(chip("✅ already downloaded", "ok") + " in <code>%s</code>; downloading again only fetches "
                     "missing or changed files, unless you tick <b>Download everything again</b>." % esc(local))

    if kind == "dataset":
        notes.insert(0, schema_html(repo))
    policy = policy_banner(repo)
    url = "%s/%s%s" % (HUB, "" if kind == "model" else "datasets/", repo)
    print("<div style='%s'>"
          "<div style='font-size:1.05em;margin-bottom:4px'><span style='font-size:1.3em'>%s</span> "
          "<b>%s</b> <a href='%s' target='_blank' rel='noopener' style='font-size:0.85em;margin-left:6px'>"
          "open on the Hub ↗</a></div>"
          "<div>%s</div>%s</div>%s"
          % (CARD, "\U0001F917" if kind == "model" else "\U0001F4DA", esc(repo), esc(url), "".join(chips),
             "".join("<div style='margin-top:6px;font-size:0.9em'>%s</div>" % n for n in notes if n), policy))


def inference_note(repo, files, local):
    """What the inference job does with a Hub model: use the download, or download it first."""
    if local:
        return (chip("✅ downloaded", "ok") + " The job uses <code>%s</code>; nothing is downloaded." % esc(local))
    ignore = skipped_weights([f.get("rfilename", "") for f in files])
    size = kept_size(files, ignore)
    text = (chip("⬇ downloaded first", "stat") + " The job downloads %s into <code>%s</code> before it runs; "
            "after that it is under <b>Your downloads</b>." % (human_size(size), esc(default_folder("model", repo))))
    if ignore:
        text += " Other weight formats (%s) are skipped." % esc(" ".join(ignore))
    if size > BIG_DOWNLOAD_GB * 1024 ** 3:
        text += ("<div style='margin-top:4px'>%s Downloading %s takes a while and uses GPU time. Use the "
                 "<b>Download</b> workflow first (a small CPU job), then pick the model under "
                 "<b>Your downloads</b>.</div>" % (chip("⚠ large", "warn"), human_size(size)))
    return text


# --------------------------------------------------------------------------- downloads list

def folder_status(path):
    return os.path.isdir(path) and bool(os.listdir(path))


def downloads():
    sections = []
    total = 0
    for kind, icon, title in (("model", "\U0001F917", "Models"), ("dataset", "\U0001F4DA", "Datasets")):
        items = load_records(kind)
        total += len(items)
        if not items:
            continue
        rows = []
        for i in items:
            ok = folder_status(i.get("path", ""))
            rows.append(
                "<div style='padding:6px 4px;border-bottom:1px solid #f1f3f5'>"
                "<div>%s <b>%s</b> %s %s</div>"
                "<div style='font-size:0.8em;color:#6c757d'>%s · %s%s</div>"
                "<div style='font-size:0.8em;color:#868e96;font-family:monospace'>\U0001F4C2 %s</div></div>"
                % ("✅" if ok else "❌", esc(i.get("repo_id", "?")),
                   chip(i.get("revision") or "main", "muted"),
                   "" if ok else chip("folder missing", "warn"),
                   esc(human_size(i.get("size", 0))), esc(i.get("date", "")[:16].replace("T", " ")),
                   (" · only " + esc(" ".join(i["patterns"]))) if i.get("patterns") else "",
                   esc(i.get("path", ""))))
        sections.append("<div style='margin:6px 0 2px 0;font-weight:600'>%s %s (%d)</div>%s"
                        % (icon, title, len(items), "".join(rows)))
    if not total:
        body = ("<div style='padding:10px;color:#6c757d;text-align:center'>Nothing downloaded yet. Pick a model "
                "or dataset below and run the download: it shows up here when the job is done. \U0001F680</div>")
    else:
        body = "<div style='padding:4px 12px 8px 12px'>%s</div>" % "".join(sections)
    print("<details%s style='margin:6px 0;border:1px solid #f3e2a8;border-radius:8px;overflow:hidden'>"
          "<summary style='padding:7px 12px;cursor:pointer;background:linear-gradient(90deg,%s33,%s22);"
          "user-select:none'>\U0001F4E6 <b>Your downloads</b> (%d)</summary>%s</details>"
          % (" open" if env("OPEN") else "", YELLOW, ORANGE, total, body))


def options(kind):
    """Dropdown options of the downloads of one kind: value = folder, label = id · size · date."""
    opts = []
    seen = set()
    for i in load_records(kind):
        path = i.get("path", "")
        if path in seen or not folder_status(path):
            continue
        seen.add(path)
        label = "%s  ·  %s  ·  %s" % (i.get("repo_id", "?"), human_size(i.get("size", 0)),
                                       i.get("date", "")[:10])
        if restricted(i.get("repo_id", "")):
            label = "\u26d4 " + label
        opts.append({"value": path, "label": label})
    print(json.dumps(opts))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    kind = sys.argv[2] if len(sys.argv) > 2 else "model"
    if kind not in KINDS:
        kind = "model"
    if cmd == "search":
        search(kind)
    elif cmd == "card":
        card(kind)
    elif cmd == "downloads":
        downloads()
    elif cmd == "options":
        options(kind)
    else:
        sys.stderr.write(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
