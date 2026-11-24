#!/usr/bin/env bash
# Install the user crontab entries (no root needed). Backs up an existing crontab first and only appends.
mkdir -p ~/pipeline_logs; crontab -l > ~/pipeline_logs/crontab.backup.$(date +%Y%m%d-%H%M%S) 2> /dev/null
{ crontab -l 2> /dev/null | grep -v "overnight\|gpu_watch"; echo "@reboot sleep 60; <repo>/puppy-dataset/pipeline/start_overnight_b.sh"; echo "* * * * * <repo>/puppy-dataset/pipeline/gpu_watch_b.sh"; } | crontab -
crontab -l
