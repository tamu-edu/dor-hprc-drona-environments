#!/bin/bash
# Small download: runs on a login node over ssh, without a Slurm job; as a job when ssh to it fails. It goes on when you
# close the browser; the output is also in download.log.
source /etc/profile

login_host="[LOGIN_HOST]"   # login_host in Drona's config.yml
ssh_options=(-n -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
folder=$(printf %q "$PWD")

if ! ssh "${ssh_options[@]}" "$login_host" "test -f $folder/config.json"; then
    echo "Cannot use login node $login_host; submitting a Slurm job instead."
    exec "$DRONA_RUNTIME_DIR/schedulers/slurm/drona_wf_driver_sbatch" hf-job.slurm
fi

echo "On login node $login_host"
set -o pipefail
command="cd $folder && [RUN_DOWNLOAD]"
ssh "${ssh_options[@]}" "$login_host" "bash -lc $(printf %q "$command")" 2>&1 | tee download.log
status=$?
if [[ $status -ne 0 ]]; then
    echo "The download stopped. Run it again to go on where it stopped, or choose Run as: Slurm job." >&2
fi
exit $status
