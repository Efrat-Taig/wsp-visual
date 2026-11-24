#!/usr/bin/env bash
# Every minute (cron): log GPU utilisation; start the queue if it is not running; restart it if the GPU was idle for 10 minutes. Uploads the log every 10 min.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin   # cron gives only /usr/bin:/bin; gcloud lives in /snap/bin
LOG=~/pipeline_logs/gpu_util.csv; IDLE=~/.gpu_idle_count; mkdir -p ~/pipeline_logs
U=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2> /dev/null | tr -d ' ') || U=""
case "$U" in [0-9]*,[0-9]*) ;; *) U="";; esac
echo "$(date -u +%FT%TZ),${U:-NA}" >> "$LOG"
UTIL=${U%%,*}
if [ -n "$UTIL" ] && [ "$UTIL" -lt 5 ] 2> /dev/null; then n=$(( $(cat $IDLE 2> /dev/null || echo 0) + 1 )); else n=0; fi; echo $n > $IDLE
RUNNING=0; flock -n ~/.overnight.lock true || RUNNING=1
DONE=$(gcloud storage ls gs://<bucket>/pilot2b/_state/_ALL_DONE > /dev/null 2>&1 && echo 1 || echo 0)
if [ "$DONE" = 0 ]; then
  if [ $RUNNING = 0 ]; then nohup <repo>/puppy-dataset/pipeline/start_overnight_b.sh > /dev/null 2>&1 &
  elif [ $n -ge 10 ] && [ -n "$UTIL" ]; then echo "$(date -u +%FT%TZ) GPU idle 10 min, restarting queue" >> ~/pipeline_logs/watchdog.log; pkill -f "pipeline/overnight_b.py"; sleep 5; echo 0 > $IDLE; nohup <repo>/puppy-dataset/pipeline/start_overnight_b.sh > /dev/null 2>&1 & fi
fi
[ $(( 10#$(date +%M) % 10 )) -eq 0 ] && gcloud storage cp "$LOG" gs://<bucket>/pilot2b/_status/gpu_util.csv > /dev/null 2>&1
