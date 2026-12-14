#!/usr/bin/env python3
"""AlphaFold 3 input files for a batch: one JSON per prediction.

  make_inputs.py --fasta LIST [--target TARGET] --out DIR [--seeds N]   write DIR/<name>.json for every record of LIST
  make_inputs.py --json FOLDER --out DIR [--seeds N]                    the same from a folder with your own JSON files
  make_inputs.py --check FOLDER                                         only check a folder with JSON files

LIST: a FASTA file with proteins, one prediction per record, named after the first word of its header.
Chains of one complex are separated by ":" (two copies: SEQ:SEQ).
TARGET: a FASTA file whose chains are added to every prediction (screening: the target with each candidate).
The target gets the first chain IDs (A, ...), so it has the same IDs in every result.
--seeds N: an input with one seed s gets the seeds s ... s+N-1; an input that lists several keeps its own. They are
written into the files, because AlphaFold's --num_seeds stops the whole batch on an input that lists several.
--info FILE: also write what run_batch.py needs to know (target chains, folders of files the inputs refer to).

Everything is checked before the job, because AlphaFast stops the whole batch on an input it cannot read,
and writes two inputs with the same name to one folder. Exit 1 = problems, nothing written. Files that are already in
DIR with the same content are fine (the batch is submitted again and goes on); different ones are a problem.
Python 3.6 compatible, standard library only. utils.py uses the functions for the preview.
"""
import argparse
import json
import os
import re
import string
import sys

LETTERS = re.compile(r"[A-Z]+$")
NUCLEOTIDES = re.compile(r"[ACGTUN]{12,}$")
POLYMERS = ("protein", "rna", "dna")
PATH_KEYS = ("unpairedMsaPath", "pairedMsaPath", "mmcifPath", "userCCDPath")   # files an input can refer to


def output_name(name):
    """The folder name AlphaFold 3 makes of an input's name."""
    return "".join(c for c in name.replace(" ", "_") if c in string.ascii_letters + string.digits + "_-.")


def chain_id(i):
    """A ... Z, AA, BA, ... (the order AlphaFold 3 uses)"""
    out = ""
    i += 1
    while i:
        i, rest = divmod(i - 1, 26)
        out += string.ascii_uppercase[rest]
    return out


def read_fasta(path, problems):
    """[(name, [chain sequence, ...])]"""
    file_name = os.path.basename(path)
    records = []
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                records.append([(line[1:].split() or [""])[0], ""])
            elif line and not line.startswith(";"):
                if not records:
                    problems.append("%s does not start with a '>' line, so it is not a FASTA file" % file_name)
                    return []
                records[-1][1] += "".join(line.split())
    if not records:
        problems.append("%s has no sequences" % file_name)
    out = []
    for number, (name, text) in enumerate(records, 1):
        where = "%s, record %d (%s)" % (file_name, number, name or "no name")
        chains = [c.rstrip("*") for c in text.upper().split(":")]
        for chain in chains:
            if not chain:
                problems.append("%s: %s" % (where, "an empty chain" if len(chains) > 1 else "no sequence"))
            elif not LETTERS.match(chain):
                problems.append("%s: not amino acids: %s" % (where, " ".join(sorted(set(re.sub("[A-Z]", "", chain))))))
            elif NUCLEOTIDES.match(chain):
                problems.append("%s: looks like DNA or RNA; a FASTA file is for proteins, use JSON files for this" % where)
        out.append((name, chains))
    return out


def check_names(names, problems):
    """names: [(name, where it comes from)]. Names that differ only in capitals clash on some computers."""
    seen = {}
    for name, where in names:
        folder = output_name(name)
        if not folder.strip("."):
            problems.append("%s: no usable name" % where)
        elif folder.lower() in seen:
            problems.append("%s: the name %s is already used (%s)" % (where, folder, seen[folder.lower()]))
        else:
            seen[folder.lower()] = where


def from_fasta(fasta, target, problems):
    """(inputs, number of target chains)"""
    records = read_fasta(fasta, problems)
    target_chains = [c for _, chains in read_fasta(target, problems) for c in chains] if target else []
    check_names([(name, "%s, record %d" % (os.path.basename(fasta), i)) for i, (name, _) in enumerate(records, 1)],
                problems)
    inputs = []
    for name, chains in records:
        merged = []                         # identical chains become one entry with several IDs
        for i, sequence in enumerate(target_chains + chains):
            entry = next((m for m in merged if m["sequence"] == sequence), None)
            if entry:
                entry["id"].append(chain_id(i))
            else:
                merged.append({"id": [chain_id(i)], "sequence": sequence})
        inputs.append({"name": output_name(name), "modelSeeds": [1], "sequences": [{"protein": m} for m in merged],
                       "dialect": "alphafold3", "version": 1})
    return inputs, len(target_chains)


def with_seeds(data, seeds):
    listed = data.get("modelSeeds")
    if seeds > 1 and isinstance(listed, list) and len(listed) == 1 and isinstance(listed[0], int):
        data["modelSeeds"] = list(range(listed[0], listed[0] + seeds))
    return data


def absolute_paths(item, folder, files):
    """Make the file names in an input absolute (the input is copied); the names are added to files."""
    if isinstance(item, dict):
        for key, value in item.items():
            if key in PATH_KEYS and isinstance(value, str) and value:
                item[key] = os.path.realpath(os.path.join(folder, value))
                files.append(item[key])
            else:
                absolute_paths(value, folder, files)
    elif isinstance(item, list):
        for value in item:
            absolute_paths(value, folder, files)


def write(inputs, out, problems):
    texts = {output_name(str(d["name"])) + ".json": json.dumps(d, indent=1) for d in inputs}
    if os.path.isdir(out):
        for file_name in sorted(f for f in os.listdir(out) if f.endswith(".json")):
            with open(os.path.join(out, file_name)) as f:
                if f.read() != texts.get(file_name):
                    problems.append("%s already has other input files (%s); use a new job location"
                                    % (os.path.abspath(out), file_name))
                    return
    os.makedirs(out, exist_ok=True)
    for file_name, text in texts.items():
        path = os.path.join(out, file_name)
        with open(path + ".tmp", "w") as f:
            f.write(text)
        os.replace(path + ".tmp", path)


def polymers(data):
    """(kind, entry) of every protein, RNA and DNA entry."""
    for item in data["sequences"]:
        for kind, entry in (item.items() if isinstance(item, dict) else []):
            if kind in POLYMERS:
                yield kind, entry if isinstance(entry, dict) else {}


def check(folder, problems):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".json"))
    if not files:
        problems.append("%s has no .json files" % folder)
    inputs, names = [], []
    for file_name in files:
        try:
            with open(os.path.join(folder, file_name)) as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            problems.append("%s cannot be read: %s" % (file_name, e))
            continue
        if not isinstance(data, dict):
            problems.append("%s is not an AlphaFold 3 input (files of the AlphaFold Server are lists)" % file_name)
            continue
        if data.get("dialect") != "alphafold3" or "version" not in data:
            problems.append('%s: "dialect": "alphafold3" or "version" is missing' % file_name)
        if not data.get("modelSeeds"):
            problems.append('%s: "modelSeeds" is empty; list at least one seed, e.g. [1]' % file_name)
        if not isinstance(data.get("sequences"), list) or not data["sequences"]:
            problems.append('%s: "sequences" is empty' % file_name)
            data["sequences"] = []
        for kind, entry in polymers(data):
            if not LETTERS.match(str(entry.get("sequence", ""))):
                problems.append("%s: a %s sequence is empty or has other characters than capital letters" % (file_name, kind))
        inputs.append(data)
        names.append((str(data.get("name") or ""), file_name))
    check_names(names, problems)
    return inputs


def residues(data):
    """Residues of the protein, RNA and DNA chains (ligands not counted)."""
    return sum((len(e["id"]) if isinstance(e.get("id"), list) else 1) * len(str(e.get("sequence", "")))
               for _, e in polymers(data))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta")
    ap.add_argument("--target")
    ap.add_argument("--json", metavar="FOLDER")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--info", metavar="FILE")
    ap.add_argument("--check", metavar="DIR")
    args = ap.parse_args()
    if sum(map(bool, (args.check, args.fasta, args.json))) != 1 or bool(args.check) == bool(args.out):
        ap.error("give --fasta or --json with --out, or --check")
    problems, inputs, files, target_chains = [], [], [], 0
    try:
        if args.fasta:
            inputs, target_chains = from_fasta(args.fasta, args.target, problems)
        else:
            folder = args.json or args.check
            inputs = check(folder, problems)
            absolute_paths(inputs, os.path.abspath(folder), files)
            problems.extend("a file that an input refers to is not there: " + f for f in files if not os.path.isfile(f))
        if args.out:      # these folders are mounted in the container as FROM:TO,FROM:TO
            problems.extend("the folder name %s has a comma or colon, which the container cannot use" % d
                            for d in sorted({os.path.realpath(os.getcwd())} | {os.path.dirname(f) for f in files})
                            if re.search("[,:]", d))
        inputs = [with_seeds(d, args.seeds) for d in inputs]
        if args.out and not problems:
            write(inputs, args.out, problems)
        if args.info and not problems:
            os.makedirs(os.path.dirname(os.path.abspath(args.info)), exist_ok=True)
            with open(args.info, "w") as f:
                json.dump({"target_chains": [chain_id(i) for i in range(target_chains)],
                           "binds": sorted({os.path.dirname(p) for p in files})}, f)
    except OSError as e:
        problems.append("%s: %s" % (e.filename, e.strerror))
    if problems:
        print("ERROR: %d problem%s in the inputs:" % (len(problems), "" if len(problems) == 1 else "s"))
        for p in problems[:20]:
            print("  - " + p)
        if len(problems) > 20:
            print("  ... and %d more" % (len(problems) - 20))
        return 1
    sizes = sorted(residues(d) for d in inputs)
    proteins = {e["sequence"] for d in inputs for kind, e in polymers(d) if kind == "protein"}
    print("%d prediction%s, %s residues, %d different protein sequence%s to search"
          % (len(inputs), "" if len(inputs) == 1 else "s",
             sizes[0] if sizes[0] == sizes[-1] else "%d to %d" % (sizes[0], sizes[-1]),
             len(proteins), "" if len(proteins) == 1 else "s"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
