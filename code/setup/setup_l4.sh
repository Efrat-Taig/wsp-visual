#!/usr/bin/env bash
# Fresh L4 render server (Ubuntu 22.04, NVIDIA driver 570) -> ready to render the dataset and run the VAE/prior checks. Run from the repo: ./puppy-dataset/setup_l4.sh
set -e
WAN_REPO=Wan-AI/Wan2.1-T2V-1.3B-Diffusers; WAN_COMMIT=0fad780a534b6463e45facd96134c9f345acfa5b
cd "$(dirname "$0")"
sudo apt-get install -y -q libsm6 libice6 python3.10-venv ffmpeg
./setup_blender.sh                      # Blender 4.2.23 LTS (BLENDER_VERSION), uses the GPU with driver 570
BLENDER=./tools/blender-bin ./setup_deps.sh   # Pillow for Blender's Python
python3 -m venv --system-site-packages ~/venv_wan
~/venv_wan/bin/pip install -q -r requirements/l4.lock.txt
mkdir -p ~/hf_home ~/models ~/pipeline_logs
HF_HOME=~/hf_home ~/venv_wan/bin/hf download $WAN_REPO --revision $WAN_COMMIT --local-dir ~/models/Wan2.1-T2V-1.3B-Diffusers
echo "Render: nohup ./render_dataset.sh 2>&1 | tee /tmp/ltx_current.log &   (resumable; then ./finish_dataset.sh uploads and writes the marker)"
