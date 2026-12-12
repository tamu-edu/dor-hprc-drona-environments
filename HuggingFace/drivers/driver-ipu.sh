#!/bin/bash
# Starts the run on an IPU node over ssh: these nodes have no batch system. It goes on by itself; hf_ipu_run.py keeps the
# time limit and the status that My runs shows.
source /etc/profile

ipu_host="[IPU_HOST]"
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new)
folder=$(printf %q "$PWD")

if ! ssh "${ssh_options[@]}" "$ipu_host" "test -d $folder" < /dev/null; then
    cat >&2 <<'END'
Cannot use IPU node [IPU_HOST]: you have no access yet, or the node is down.
[IPU_ACCESS]
Until then, choose a GPU.
END
    exit 1
fi
updated=$(grep -o '"updated": [0-9]*' ipu/state.json 2>/dev/null | grep -o '[0-9]*$')
if grep -qs '"state": "running"' ipu/state.json && (( $(date +%s) - ${updated:-0} < 180 )); then
    echo "A run in this folder is still active on an IPU node; stop it first under My runs." >&2
    exit 1
fi
rm -rf ipu
# The IPU node can see changes on the shared file system a minute late: the files go through ssh, and it writes them itself.
# It also does not define $SCRATCH.
command="export SCRATCH=$(printf %q "$SCRATCH"); cd $folder && rm -rf ipu && mkdir ipu && tar -xmf - && { setsid nohup python3 hf_ipu_run.py [IPU_HOURS] $(date +%s) > ipu/runner.log 2>&1 < /dev/null & }"
tar -cf - ipu-run.sh config.json hf_*.py | ssh "${ssh_options[@]}" "$ipu_host" "bash -lc $(printf %q "$command")"
for _ in {1..15}; do
    if [[ -f ipu/state.json ]]; then
        echo "Started on IPU node $ipu_host. Follow it under My runs; the model is compiled first, which takes minutes."
        exit 0
    fi
    sleep 1
done
echo "The run did not start on $ipu_host:" >&2
cat ipu/runner.log >&2
exit 1
