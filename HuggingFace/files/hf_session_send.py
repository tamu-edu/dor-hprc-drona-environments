#!/usr/bin/env python3
"""Use a loaded model -> running inference session (Python 3.6+, standard library only).

    hf_session_send.py run SESSION_DIR REQUEST.json   hand a run to the job and show its answers
    hf_session_send.py end SESSION_DIR                end the session after the current run

SESSION_DIR is <job folder>/session/<job id>; hf_infer.py (in the job) describes the files in it.
"""
import json
import os
import shutil
import sys
import time

WAIT = 120          # seconds to wait for the answers; the run itself goes on after that
TAKE_BACK = 5       # seconds an ended session gets to still pick the request up


def read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def say(text):
    # The output window may not be UTF-8
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    sys.stdout.flush()


def ended(session):
    return read(os.path.join(session, "state.json")).get("state") == "ended"


def send(session, request):
    req = read(request)
    if not isinstance(req, dict) or not req.get("input"):
        sys.exit("%s is not valid JSON with an \"input\"; nothing was sent." % os.path.basename(request))
    rid = "%s-%d" % (time.strftime("%Y%m%d-%H%M%S"), os.getpid())
    target = os.path.join(session, "requests", rid + ".json")
    hidden = os.path.join(session, "requests", "." + rid)
    shutil.copyfile(request, hidden)
    os.replace(hidden, target)
    say("Sent to the running job. Waiting for the answers ...")

    done = os.path.join(session, "done", rid + ".json")
    start, end_seen = time.time(), None
    while time.time() - start < WAIT:
        if os.path.exists(done):
            return show(session, read(done))
        if ended(session):
            end_seen = end_seen or time.time()
            if time.time() - end_seen > TAKE_BACK:
                try:
                    os.remove(target)
                except OSError:
                    pass
                sys.exit("The session ended before this run was done. Start a new session.")
        else:
            end_seen = None
        time.sleep(0.5)
    say("Not finished after %d s (a long run, or others are ahead of it). It goes on in the job; the answers "
        "appear under ANSWERS on this page." % WAIT)


def show(session, answer):
    if not answer.get("ok"):
        sys.exit("The run failed: %s\nThe session is still open; change the settings and try again."
                 % answer.get("error", "see the job log"))
    folder = answer["folder"]
    data = read(os.path.join(os.path.dirname(os.path.dirname(session)), folder, "results.json"))
    for r in data.get("results", [])[:20]:
        say("\n>>> %s\n%s" % (r["prompt"], r["output"]))
    n = len(data.get("results", []))
    if n > 20:
        say("\n... and %d more" % (n - 20))
    say("\nDone: %s (also under ANSWERS on this page)" % folder)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "end"):
        sys.exit(__doc__)
    session = os.path.abspath(sys.argv[2])
    if not os.path.isdir(os.path.join(session, "requests")):
        sys.exit("No inference session found in %s." % session)
    if ended(session):
        sys.exit("This session has already ended (%s)." % read(os.path.join(session, "state.json")).get("reason", ""))
    if sys.argv[1] == "end":
        open(os.path.join(session, "end"), "w").close()
        say("The session ends after the current run, and the job with it.")
    else:
        send(session, sys.argv[3])


if __name__ == "__main__":
    main()
