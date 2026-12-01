# SKIPPED / ANALOG Figures

## R7: Fine-tune Loss Curves
Loss curves generated for fine-tuned baseline backbones (ResNet-50 and DenseNet-121) only.
RFRKM uses a closed-form matrix solution — no iterative training, no epochs, no loss curve.
Figure R7 therefore shows loss curves for the fine-tuned baselines only and notes this in the caption.

## R14: Gradient-based Saliency
If PyTorch/torchvision is not available at run time, panel (R14) uses edge-gradient heuristics
(Sobel-like gradient of pixel intensities) as a visual substitute. This is an illustration of
attention-like structure, NOT a GradCAM implementation.
Caption in the figure explicitly states: "Illustration — gradient computation incomplete; see SKIPPED.md"
Full method: vanilla input gradients through frozen DenseNet-121, weighted by d(RFRKM-score)/d(features).

## R19d: Training-set size sensitivity
Panel (d) of R19 not computed � requires re-running on dataset size subsets.
All other R19 panels use validation-only tuning data as required.
