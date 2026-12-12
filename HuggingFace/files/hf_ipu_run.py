#!/usr/bin/env python3
"""Runs ipu-run.sh on an IPU node, which has no batch system: time limit, stop and status through files in the run's
folder (Python 3.6+, standard library only). Started by the driver over ssh:  hf_ipu_run.py HOURS TIME_OF_THE_STARTER

    ipu/state.json    {"state": "running" | "done" | "failed" | "stopped" | "timeout", "host", "started", "updated", ...}
    ipu/stop          create this file to stop the run
    ipu/run.log       output of ipu-run.sh

Times are in the clock of the machine that started the run: the clock of an IPU node can be minutes off.
"""
import json
import os
import signal
import subprocess
import sys
import time

BEAT = 20           # seconds between updates of state.json
GRACE = 20          # seconds between "please stop" and "stop now"


def main():
    limit = float(sys.argv[1]) * 3600
    shift = float(sys.argv[2]) - time.time()
    begin = time.time()
    folder = os.getcwd()
    state = {"state": "running", "host": os.uname().nodename, "pid": os.getpid(), "started": int(begin + shift),
             "limit": int(begin + shift + limit)}

    def save(**more):
        state.update(more, updated=int(time.time() + shift))
        with open("ipu/state.json.tmp", "w") as fh:
            json.dump(state, fh, indent=1)
        os.replace("ipu/state.json.tmp", "ipu/state.json")

    def gone():
        """The run's folder was deleted."""
        return not os.path.isfile(os.path.join(folder, "ipu-run.sh"))

    with open("ipu/run.log", "ab") as out:
        run = subprocess.Popen(["bash", "-l", "ipu-run.sh"], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                               start_new_session=True, env=dict(os.environ, HF_CLOCK_SHIFT=str(int(shift))))
    save()

    def end():
        for sig, wait in ((signal.SIGTERM, GRACE), (signal.SIGKILL, 5)):
            try:
                os.killpg(run.pid, sig)
            except OSError:
                return
            until = time.time() + wait
            while time.time() < until:
                run.poll()
                try:
                    os.killpg(run.pid, 0)            # anything of the run left?
                except OSError:
                    return
                time.sleep(0.5)

    def on_term(_sig, _frame):
        end()
        if not gone():
            save(state="stopped", message="the IPU node ended the run")
        sys.exit(1)
    signal.signal(signal.SIGTERM, on_term)

    beat = time.time()
    while run.poll() is None:
        time.sleep(1)
        try:
            why = ("gone" if gone() else "stopped" if os.path.exists("ipu/stop") else
                   "timeout" if time.time() - begin > limit else "")
            if why:
                end()
                if why != "gone":
                    save(state=why)
                return
            if time.time() - beat > BEAT:
                beat = time.time()
                save()
        except OSError:                              # the file system does not answer for a moment
            continue
    save(state="done" if run.returncode == 0 else "failed", exit=run.returncode)


if __name__ == "__main__":
    main()
