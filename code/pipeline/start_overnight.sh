#!/usr/bin/env bash
# Start the overnight queue if it is not already running (flock). Called by cron @reboot and by the watchdog.
mkdir -p ~/pipeline_logs
[ -f ~/.overnight_pause ] && exit 0   # pause flag: the watchdog must not restart the queue while this file exists
cd <repo> && git pull -q --ff-only 2> /dev/null
exec flock -n ~/.overnight.lock nohup ~/venv_train/bin/python <repo>/puppy-dataset/pipeline/overnight.py >> ~/pipeline_logs/overnight.log 2>&1
