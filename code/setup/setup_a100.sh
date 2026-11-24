#!/usr/bin/env bash
# Fresh A100 (Ubuntu 22.04, NVIDIA driver 570, system PyTorch 2.7.1+cu128) -> ready for the pilot chain. Run from the repo: ./puppy-dataset/setup_a100.sh
# Manual steps that cannot be scripted: add this machine's NEW deploy key (printed at the end) to the GitHub repo before cloning.
set -e
FT_COMMIT=684c0db37a97f3900b4dafdb5d21be9e84157c09          # huggingface/finetrainers
WAN_REPO=Wan-AI/Wan2.1-T2V-1.3B-Diffusers; WAN_COMMIT=0fad780a534b6463e45facd96134c9f345acfa5b
cd "$(dirname "$0")"
python3 -c "import torch; assert torch.__version__.startswith('2.7.1'), torch.__version__; assert torch.cuda.is_available()"
sudo apt-get install -y -q python3.10-venv ffmpeg
python3 -m venv --system-site-packages ~/venv_train
~/venv_train/bin/pip install -q -U pip setuptools wheel packaging
[ -d ~/finetrainers ] || git clone -q https://github.com/huggingface/finetrainers.git ~/finetrainers
git -C ~/finetrainers checkout -q $FT_COMMIT
# Patch: train on the same text conditioning the Wan pipeline uses at inference (attention mask + zeroed padding). See docs/decisions.md 2026-11-13.
git -C ~/finetrainers apply --check -R training/patches/finetrainers_t5_mask.patch 2> /dev/null || git -C ~/finetrainers apply "$PWD/training/patches/finetrainers_t5_mask.patch"
git -C ~/finetrainers apply --check -R training/patches/finetrainers_log_lr.patch 2> /dev/null || git -C ~/finetrainers apply "$PWD/training/patches/finetrainers_log_lr.patch"   # shows the real lr in the progress bar
~/venv_train/bin/pip install -q -r requirements/a100.lock.txt          # exact versions (datasets 3.3.2 is deliberate: finetrainers decodes video with decord only below 3.4.0)
~/venv_train/bin/pip install -q --no-deps -e ~/finetrainers
mkdir -p ~/hf_home ~/models ~/pipeline_logs
HF_HOME=~/hf_home ~/venv_train/bin/hf download $WAN_REPO --revision $WAN_COMMIT --local-dir ~/models/Wan2.1-T2V-1.3B-Diffusers
# optional: Node 20 + Claude Code in the home folder
if [ ! -d ~/.local/node ]; then mkdir -p ~/.local && curl -fsSL https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz | tar -xJ -C ~/.local && ln -sfn ~/.local/node-v20.18.1-linux-x64 ~/.local/node; fi
[ -f ~/.ssh/wsp_deploy ] || ssh-keygen -t ed25519 -N "" -C "$(hostname) wsp read-only" -f ~/.ssh/wsp_deploy -q
echo "Add this PUBLIC key as a read-only deploy key on github.com/<research-repo>, then add 'Host github.com / IdentityFile ~/.ssh/wsp_deploy' to ~/.ssh/config (append, never overwrite):"
cat ~/.ssh/wsp_deploy.pub
echo "Then: git clone git@github.com:<research-repo>.git <repo> && cd <repo>/puppy-dataset, and train with ./training/train_pilot.sh"
echo "  (the exact command of every released LoRA: REPRODUCE.md of the release, section 2; the queues that ran them, with their"
echo "   machines' deadlines and bucket markers: pipeline/overnight.py on machine A, pipeline/overnight_b.py on machine B)"
