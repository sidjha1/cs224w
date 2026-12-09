#!/usr/bin/env bash
# One-time setup of a Debian 12 Compute Engine VM for sweeps (CPU only).
#   gcloud compute ssh cs224w-sweep --zone us-central1-a --command 'bash -s' < scripts/cloud_setup.sh
set -euo pipefail
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git python3-venv tmux unzip curl >/dev/null
cd ~
[ -d cs224w ] || git clone -q --branch training-corpus https://github.com/sidjha1/cs224w.git
cd cs224w && git pull -q
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu   # avoid the 2+ GB CUDA wheels
.venv/bin/pip install -q -e '.[dev]'
mkdir -p data && cd data
if [ ! -d training-corpus-2026-12-09 ]; then
  curl -sSLO https://github.com/sidjha1/cs224w/releases/download/training-corpus-2026-12-09/training-corpus-2026-12-09.zip
  echo "4cbc9da2df3eabf41214037dad75ccebb113fb2b4e4bc3ccd4e194c650c81283  training-corpus-2026-12-09.zip" | sha256sum -c
  unzip -q training-corpus-2026-12-09.zip && rm training-corpus-2026-12-09.zip
fi
cd ..
.venv/bin/python -m pytest -q 2>&1 | tail -1
echo "cpus $(nproc), $(free -g | awk '/Mem/{print $2}') GB RAM, $(df -h ~ | awk 'NR==2{print $4}') free disk"
.venv/bin/python -c "import torch, torch_geometric; print('torch', torch.__version__, 'pyg', torch_geometric.__version__, 'threads', torch.get_num_threads())"
