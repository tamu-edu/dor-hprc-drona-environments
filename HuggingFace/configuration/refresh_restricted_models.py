#!/usr/bin/env python3
"""Refresh "restricted_models" in ../site/<cluster>.json (admin task).

Reads the published list of prohibited developers (THECB page, see LIST_URL) and the Hugging Face Hub, and reports:
  - names on the page without a decision yet, with Hub organisations that could belong to them
  - developers in the site file that are not (or no longer) on the page
  - organisations in the site file that do not exist on the Hub (renamed, misspelled)
  - other Hub organisations whose name matches a developer already in the site file

    ./refresh_restricted_models.py --cluster aces                  # report only
    ./refresh_restricted_models.py --cluster aces --write \\
        --org megvii-research=Megvii --keyword somemodel=Megvii \\
        --ignore Shein --ignore-org some-fan-club

The page names companies, not Hub organisations, and anyone can create an organisation with a company's name.
So nothing is added or removed by itself: --write saves only the decisions given as options.
--ignore and --ignore-org: reviewed, no entry needed, not reported again. --ignore-rest ignores every name still
without a decision. --remove-org and --remove-developer take entries out.
The page does not say whether a developer's open models are covered: that is for the site to decide.

Decisions are kept in restricted_models: "reviewed" (date of the last --write), "ignored_names", "ignored_orgs".
Exit status: 0 nothing to review, 1 something to review, 2 error (page or Hub not readable, wrong option).
Python 3.6 compatible, standard library only.
"""
import argparse
import datetime
import html
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

SITE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site")
LIST_URL = "https://www.highered.texas.gov/prohibited-software-applications-developers/"
LIST_START, LIST_END = "HB 127", "Any subsidiary or affiliate"   # text before the list, and its last item
MIN_NAMES = 20   # fewer (35 in December 2026): the page has changed, do not trust what was read
HUB = "https://huggingface.co/api/"
COMPANY_WORDS = r"\b(co|ltd|limited|holdings|group|technology|technologies|inc)\b\.?"


def fail(msg):
    sys.stderr.write("error: %s\n" % msg)
    sys.exit(2)


def fetch(url):
    """Text of a web page; None when it does not exist (404)."""
    req = urllib.request.Request(url, headers={"User-Agent": "site-config-check/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        fail("%s: %s" % (url, exc))
    except OSError as exc:
        fail("%s: %s" % (url, exc))


def listed_names(page):
    """The names on the THECB page. Stops when the page does not look as expected."""
    end = page.find(LIST_END)
    start = page.rfind(LIST_START, 0, max(end, 0))
    if end < 0 or start < 0:
        fail("the list was not found on %s: the page has changed, adapt listed_names()" % LIST_URL)
    items = re.findall(r"(?is)<li\b[^>]*>(.*?)</li>", page[start:end])
    names = [" ".join(html.unescape(re.sub(r"<[^>]+>", "", i)).split()) for i in items]
    names = [n for n in names if n]
    if len(names) < MIN_NAMES:
        fail("only %d names found on %s: the page has changed, adapt listed_names()" % (len(names), LIST_URL))
    return names


def names_developer(listed, developer):
    """True when a listed name is this developer: "Tencent Holdings Ltd." is Tencent."""
    return re.match(re.escape(developer) + r"(?!\w)", listed, re.I) is not None


def search_terms(name):
    """Hub search words of a company: "Megvii/Megvii Technology Limited" -> ["megvii"]."""
    terms = []
    for part in re.sub(r"\(.*?\)", "", name).split("/"):
        term = " ".join(re.sub(COMPANY_WORDS, "", part.lower()).split())
        if len(term) > 2 and term not in terms:
            terms.append(term)
    return terms


def hub_json(path):
    text = fetch(HUB + path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        fail("%s%s: the answer is not JSON" % (HUB, path))


def org_info(org):
    """The Hub's overview of an organisation; None when there is none of that name."""
    return hub_json("organizations/%s/overview" % urllib.parse.quote(org, safe=""))


def find_orgs(name, skip):
    """[(organisation, full name, models)] on the Hub matching a company name, with at least one model."""
    found = {}
    for term in search_terms(name):
        query = urllib.parse.urlencode({"q": term, "type": "org", "limit": 10})
        for org in (hub_json("quicksearch?" + query) or {}).get("orgs", []):
            if org["name"].lower() not in skip and org["name"] not in found:
                models = (org_info(org["name"]) or {}).get("numModels", 0)
                if models:
                    found[org["name"]] = (org["name"], org.get("fullname", ""), models)
    return sorted(found.values(), key=lambda o: -o[2])


def print_orgs(orgs):
    for org, full, models in orgs:
        print("      %-32s %5d models   %s" % (org, models, full.strip()))


def pairs(values, option):
    out = []
    for value in values:
        key, _, developer = (v.strip() for v in value.partition("="))
        if not (key and developer):
            fail("%s %s: write it as NAME=DEVELOPER" % (option, value))
        out.append((key, developer))
    return out


def drop(table, key):
    """Remove a key, upper and lower case alike; True when it was there."""
    hits = [k for k in table if k.lower() == key.lower()]
    for k in hits:
        del table[k]
    return bool(hits)


def add_ignored(policy, key, values):
    if values:
        policy[key] = sorted(set(policy.get(key, [])) | set(values), key=str.lower)


def developers(policy):
    return sorted(set(policy.get("orgs", {}).values()) | set(policy.get("name_keywords", {}).values()), key=str.lower)


def undecided(policy, names):
    """Listed names that are neither a developer in the site file nor ignored."""
    ignored = {n.lower() for n in policy.get("ignored_names", [])}
    return [n for n in names if n.lower() not in ignored
            and not any(names_developer(n, d) for d in developers(policy))]


def apply_options(policy, args, names):
    """Put the decisions given as options into the policy (in memory)."""
    orgs, words = policy.setdefault("orgs", {}), policy.setdefault("name_keywords", {})
    for org in args.remove_org:
        if not drop(orgs, org):
            fail("--remove-org %s: not in the site file" % org)
    for developer in args.remove_developer:
        hits = [(t, k) for t in (orgs, words) for k, v in t.items() if v.lower() == developer.lower()]
        if not hits:
            fail("--remove-developer %s: not in the site file" % developer)
        for table, key in hits:
            del table[key]
    for org, developer in pairs(args.org, "--org"):
        info = org_info(org)
        if not info:
            fail("--org %s: no such organisation on the Hub" % org)
        drop(orgs, org)
        orgs[info.get("name", org)] = developer
    for word, developer in pairs(args.keyword, "--keyword"):
        if not re.match(r"^[a-z0-9]+$", word.lower()):
            fail("--keyword %s: letters and digits only (it is compared with the start of each word)" % word)
        words[word.lower()] = developer
    on_page = {n.lower(): n for n in names}
    for name in args.ignore:
        if name.lower() not in on_page:
            fail("--ignore %s: not on the page (write the name as the report shows it)" % name)
    add_ignored(policy, "ignored_names", [on_page[n.lower()] for n in args.ignore])
    add_ignored(policy, "ignored_orgs", args.ignore_org)
    if args.ignore_rest:
        add_ignored(policy, "ignored_names", undecided(policy, names))


def report(policy, names):
    """Print what needs a decision; returns the number of findings."""
    orgs = policy.get("orgs", {})
    skip = {o.lower() for o in list(orgs) + policy.get("ignored_orgs", [])}
    known = developers(policy)
    print("%d names on %s" % (len(names), LIST_URL))
    print("%d developers, %d organisations in the site file; last reviewed: %s"
          % (len(known), len(orgs), policy.get("reviewed", "no date")))

    new = undecided(policy, names)
    print("\nON THE PAGE, NO DECISION YET: %d   (--org ORG=DEVELOPER or --ignore NAME)" % len(new))
    for name in new:
        print("  " + name)
        print_orgs(find_orgs(name, skip))

    gone = [d for d in known if not any(names_developer(n, d) for n in names)]
    print("\nIN THE SITE FILE, NOT ON THE PAGE: %d   (--remove-developer, unless another policy names them)" % len(gone))
    for developer in gone:
        print("  " + developer)

    missing = [o for o in orgs if not org_info(o)]
    print("\nORGANISATIONS NOT FOUND ON THE HUB: %d   (--remove-org)" % len(missing))
    for org in missing:
        print("  %s (%s)" % (org, orgs[org]))

    more = [(d, find_orgs(d, skip)) for d in known]
    count = sum(len(found) for _, found in more)
    print("\nOTHER ORGANISATIONS WITH A MATCHING NAME: %d   (--org or --ignore-org; check who runs them:"
          " https://huggingface.co/ORG)" % count)
    for developer, found in more:
        if found:
            print("  " + developer)
            print_orgs(found)
    return len(new) + len(gone) + len(missing) + count


def save(path, site):
    fd, tmp = tempfile.mkstemp(dir=SITE_DIR, suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(site, indent=2) + "\n")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description="Compare restricted_models in ../site/<cluster>.json with the published "
                                             "list and the Hub; save your decisions with --write.")
    ap.add_argument("--cluster", default=os.environ.get("DRONA_CLUSTER", ""))
    many = {"action": "append", "default": []}
    ap.add_argument("--org", metavar="ORG=DEVELOPER", help="add a Hub organisation", **many)
    ap.add_argument("--keyword", metavar="WORD=DEVELOPER", help="add a word that starts model names", **many)
    ap.add_argument("--ignore", metavar="NAME", help="name on the page that needs no entry", **many)
    ap.add_argument("--ignore-rest", action="store_true", help="ignore all names still without a decision")
    ap.add_argument("--ignore-org", metavar="ORG", help="organisation that is not the developer's", **many)
    ap.add_argument("--remove-org", metavar="ORG", help="take an organisation out", **many)
    ap.add_argument("--remove-developer", metavar="DEVELOPER", help="take out all entries of a developer", **many)
    ap.add_argument("--write", action="store_true", help="save the decisions (without it: report only)")
    args = ap.parse_args()
    cluster = args.cluster.strip().lower()
    if not cluster:
        fail("no cluster name: give --cluster or set DRONA_CLUSTER")
    path = os.path.join(SITE_DIR, cluster + ".json")
    try:
        with open(path) as fh:
            site = json.load(fh)
    except (OSError, ValueError) as exc:
        fail("%s: %s (generate_hf_site.py makes the site file)" % (path, exc))
    policy = site.setdefault("restricted_models", {})

    names = listed_names(fetch(LIST_URL) or "")
    apply_options(policy, args, names)
    findings = report(policy, names)
    if args.write:
        policy["reviewed"] = datetime.date.today().isoformat()
        save(path, site)
        print("\nwrote %s" % path)
    else:
        print("\nnothing written (report only; --write saves the decisions given as options)")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
