#!/usr/bin/env bash
# BreakHis chain (resumable, one heavy job at a time). Order: frozen patient-wise (primary) -> fine-tuned ResNet-50 per magnification (100X, 400X first) -> frozen image-level (secondary, ResNet-50 only, 3 splits).
cd "$(dirname "$0")"
python src/extract_breakhis.py                                                              # frozen features, all 7909 images (done once, ~40 min)
python src/run_breakhis.py --setting frozen --protocol patient --jobs 6                    # 3 backbones x 4 mags x 5 patient-wise splits (60 runs)
for mag in 100X 400X 40X 200X; do
  python src/finetune_breakhis.py --mag $mag                                                # ResNet-50 fine-tuning on split-0 train patients (checkpointed)
  python src/run_breakhis.py --setting ft --protocol patient --backbones resnet50 --mags $mag --seeds 0 --jobs 6
done
python src/run_breakhis.py --setting frozen --protocol image --backbones resnet50 --seeds 0 1 2 --jobs 6   # secondary protocol (patients overlap), reduced
echo BREAKHIS_CHAIN_DONE
