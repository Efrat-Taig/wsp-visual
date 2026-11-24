#!/usr/bin/env bash
# Machine B: start its queue if it is not already running (flock). Called by cron @reboot and by gpu_watch_b.sh. Pause flag ~/.overnight_pause stops restarts.
mkdir -p ~/pipeline_logs
[ -f ~/.overnight_pause ] && exit 0
cd <repo> && git pull -q --ff-only 2> /dev/null
exec flock -n ~/.overnight.lock nohup ~/venv_train/bin/python <repo>/puppy-dataset/pipeline/overnight_b.py >> ~/pipeline_logs/overnight.log 2>&1
