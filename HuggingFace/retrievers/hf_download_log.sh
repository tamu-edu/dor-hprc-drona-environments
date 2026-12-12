#!/bin/bash
# Output of a download that ran on a login node (download.log): HTML. JOB_DIR.
log="$JOB_DIR/download.log"
if [[ "$JOB_DIR" == /* && -f "$log" ]]; then
    echo "<pre style='white-space:pre-wrap;margin:0'>$(tail -n 40 "$log" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g')</pre>"
else
    echo "<span class='text-muted'>This run has no job and no download log.</span>"
fi
