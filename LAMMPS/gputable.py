#!/usr/bin/env python3
"""Accelerator availability card on the LAMMPS create page: one table, a row group per accelerator type
with the number of free accelerators per node and how many nodes have that many.

Reads the shared drona_gpu_availability.sh JSON on stdin ({"types": [{"type", "nodes",
"free": {free GPUs per node: node count}, ...}]}): only usable nodes count as free (not
planned, reserved, drained or with no free CPUs/memory; see that retriever). Types and labels come from
the site file (accel_info.py), in its order, so the rows match the hardware filter; without that
file only a short note is shown (the page is CPU-only then). Types with nothing free get no rows. FILTER_ACCEL (the checked hardware filter) dims the other rows.
"""
import json
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from accel_info import card, e, load_accelerators, parse_list  # noqa: E402

SKIP = {"ve"}   # vector engine: not a GPU for LAMMPS


def parse_types(data):
    """({type: node count}, {type: {free GPUs per node: node count}}) from drona_gpu_availability.sh."""
    totals, free = {}, OrderedDict()
    for t in (data or {}).get("types", []):
        name = str(t.get("type", "")).lower()
        if not name:
            continue
        totals[name] = int(t.get("nodes", 0))
        per_node = {int(k): int(v) for k, v in (t.get("free") or {}).items() if int(v) > 0}
        if per_node:
            free[name] = per_node
    return totals, free


def plural(n, word):
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


def render(data, accelerators, checked):
    totals, free = parse_types(data)

    if accelerators:
        types = [(a["value"].lower(), a.get("label", a["value"])) for a in accelerators
                 if a["value"].lower() != "cpu"]
    else:
        names = list(totals) + [n for n in free if n not in totals]
        types = [(n, n.upper() + " GPU") for n in names if n not in SKIP]

    rows = []
    for name, label in types:
        by_gpus = free.get(name, {})
        nodes = sum(by_gpus.values())
        if not nodes:
            continue
        off = bool(checked) and name not in checked
        total = totals.get(name)
        sub = "%d of %d nodes free" % (nodes, total) if total else plural(nodes, "node") + " free"
        counts = sorted(by_gpus.items(), key=lambda kv: -kv[0])
        for i, (per_node, n) in enumerate(counts):
            first = ("<td rowspan='%d' class='type'>%s<div class='muted'>%s</div></td>"
                     % (len(counts), e(label), e(sub))) if i == 0 else ""
            cls = [c for c in ("off" if off else "", "start" if i == 0 and rows else "",
                                          "inner" if i else "") if c]
            attr = " class='%s'" % " ".join(cls) if cls else ""
            rows.append("<tr%s>%s<td class='num'><b>%d</b></td><td class='num'>%d</td></tr>"
                        % (attr, first, per_node, n))

    if not types:
        return card("<div class='muted'>No accelerator nodes on this cluster.</div>")
    if rows:
        body = ("<table class='avail'><tr><th>Accelerator</th><th class='num'>Free per node</th>"
                "<th class='num'>Nodes</th></tr>%s</table>" % "".join(rows))
    else:
        body = "<div>No accelerator nodes are free right now.</div>"
    notes = []
    notes.append("Nodes held for waiting jobs, reserved or without free CPUs or memory are not counted.")
    if checked and rows:
        notes.append("Dimmed: not checked in the hardware filter.")
    return card("%s<div class='muted foot'>%s</div>" % (body, " ".join(notes)))


def main():
    try:
        data = json.loads(sys.stdin.read())
    except ValueError as err:
        return card("<div class='muted'>Accelerator availability is not available right now (%s).</div>" % e(err))
    accelerators = load_accelerators()
    if not accelerators:
        return card("<div class='muted'>GPU availability is shown once the accelerator list for this "
                    "cluster is set up (see the note at the top of the page).</div>")
    checked = set(parse_list(os.environ.get("FILTER_ACCEL", ""))) - {"cpu"}
    return render(data, accelerators, checked)


if __name__ == "__main__":
    print(main())
