#!/usr/bin/env bash
# Lung chain (frozen features only, own 35/35/30 split; resumable, one heavy job at a time). Primary: split 42 for 3 backbones; then splits 70 and 165.
cd "$(dirname "$0")"
python src/extract_lung.py --backbones resnet50 efficientnet_b0 densenet121
python src/run_lung.py --seeds 42 --jobs 4
python src/run_lung.py --seeds 70 165 --jobs 4
echo LUNG_CHAIN_DONE
