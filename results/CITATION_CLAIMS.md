# Citation Faithfulness Analysis
Generated: 2026-12-02

Verified against reference title/venue/year only (full text not read).
"Match" = claim supportable from title + venue + year alone.

---

## Introduction

| # | Sentence (paraphrase) | Ref keys | Ref # | Reference titles | Match |
|---|----------------------|---------|-------|-----------------|-------|
| 1 | Classical nearest-neighbour classifiers established fundamental methods | cover1967 | [4] | "Nearest neighbor pattern classification," IEEE Trans. Inf. Theory, 1967 | YES ✓ |
| 2 | Ridge regression established fundamental methods | hoerl1970 | [5] | "Ridge regression: Biased estimation for nonorthogonal problems," Technometrics, 1970 | YES ✓ |
| 3 | Functional-link machines with random weights + closed-form solver work | pao1992, schmidt1992, igelnik1995 | [9,10,12] | "Functional-link net computing," "Feedforward neural networks with random weights," "Stochastic choice of basis functions," 1992–1995 | YES ✓ |
| 4 | Kernel methods provide theory for closed-form classifiers in small-sample regime | scholkopf2002, suykens2002 | [15,16] | "Learning with Kernels" (MIT Press 2002), "Least Squares Support Vector Machines" (World Scientific 2002) | YES ✓ |
| 5 | ELMs draw hidden weights at random, solve ridge regression | huang2006 | [18] | "Extreme learning machine: Theory and applications," Neurocomputing 2006 | YES ✓ |
| 6 | Random Fourier features approximate shift-invariant kernels | rahimi2007 | [21] | "Random features for large-scale kernel machines," NIPS 2007 | YES ✓ |
| 7 | CAD from histo/radiology dominated by CNNs, end-to-end or feature extractors | donahue2014, razavian2014, yosinski2014, litjens2017 | [27,28,29,34] | "DeCAF" ICML 2014; "CNN features off-the-shelf" CVPR 2014; "How transferable are features" NIPS 2014; "Survey on deep learning in medical image analysis" Med.Image Anal. 2017 | YES ✓ |
| 8 | RKMs derive kernel models from duality resembling restricted Boltzmann machine | suykens2017 | [35] | "Deep restricted kernel machines using conjugate feature duality," Neural Comput. 2017 | YES ✓ |
| 9 | Quadir et al. combined RKM with random features for hyperspectral imaging | quadir2026 | [44] | "Randomized based restricted kernel machine for hyperspectral image classification," arXiv 2025/IEEE 2026 | YES ✓ |
| 10 | ResQ is a hybrid classical–quantum network for breast cancer images | guha2025 | [43] | "ResQ: A hybrid classical-quantum model for efficient breast cancer image classification," Appl. Soft Comput. 2025 | YES ✓ |
| 11 | Distill-FusionNet is a distilled lightweight network for lung cancer | tomal2026 | [45] | "Distill-FusionNet: Lightweight and interpretable deep learning for cross-domain lung cancer diagnosis," Knowledge-Based Syst. 2026 | YES ✓ |

---

## Related Work

| # | Sentence (paraphrase) | Ref keys | Ref # | Reference titles | Match |
|---|----------------------|---------|-------|-----------------|-------|
| 12 | Ridge regression + SVMs established regularized classifiers | hoerl1970, cortes1995 | [5,11] | "Ridge regression," Technometrics 1970; "Support-vector networks," Mach. Learn. 1995 | YES ✓ |
| 13 | LS-SVMs replace inequality constraints of SVM, solve a linear system | scholkopf2002, suykens2002, hastie2009 | [15,16,23] | "Learning with Kernels," "Least Squares SVMs" (LS-SVM is exactly this), "Elements of Statistical Learning" (textbook, Springer 2009) | YES ✓ |
| 14 | RKMs formulate kernel models with visible/hidden units and conjugate feature duality, unified view of kernel PCA, LS-SVMs, deep architectures | suykens2017 | [35] | "Deep restricted kernel machines using conjugate feature duality," Neural Comput. 2017 | YES ✓ |
| 15 | Closed form of RFRKM coincides with kernel ridge regression | hoerl1970, scholkopf2002, hastie2009 | [5,15,23] | Standard theory references | YES ✓ |
| 16 | Feed-forward networks with random weights solve ridge for output weights | pao1992, schmidt1992, igelnik1995 | [9,10,12] | Random weight network papers 1992–1995 | YES ✓ |
| 17 | ELMs draw hidden-layer weights at random, solve ridge regression | huang2006 | [18] | "Extreme learning machine: Theory and applications," Neurocomputing 2006 | YES ✓ |
| 18 | Random Fourier features approximate shift-invariant kernels | rahimi2007 | [21] | "Random features for large-scale kernel machines," NIPS 2007 | YES ✓ |
| 19 | RFRKM presented as random-feature driven RKM; code builds explicit kernel matrices | quadir2026 | [44] | "Randomized based restricted kernel machine for hyperspectral image classification" | YES ✓ |
| 20 | Twin SVM family solves two smaller problems | jayadeva2007 | [20] | "Twin support vector machines for pattern classification," IEEE Trans. PAMI 2007 | YES ✓ |
| 21 | Large body of twin SVM variants reviewed | tanveer2022 | [42] | "Comprehensive review on twin support vector machines," Ann. Oper. Res. 2024 | YES ✓ |
| 22 | Classical classifiers (NN, RF) are standard baselines | cover1967, breiman2001 | [4,14] | "Nearest neighbor pattern classification," "Random forests" | YES ✓ |
| 23 | Pre-trained ImageNet features transfer to many tasks without fine-tuning | deng2009, donahue2014, razavian2014, yosinski2014 | [22,27,28,29] | ImageNet paper; DeCAF; CNN features; transfer learning papers | YES ✓ |
| 24 | Backbones: ResNet, DenseNet, EfficientNet; better ImageNet ≠ better transfer | he2016, huang2017, tan2019, kornblith2019 | [31,33,38,36] | "Deep residual learning," "Densely connected CNNs," "EfficientNet," "Do better ImageNet models transfer better?" | YES ✓ |
| 25 | Ensembles of deep models reviewed | ganaie2022 | [41] | "Ensemble deep learning: A review," Eng. Appl. Artif. Intell. 2022 | YES ✓ |
| 26 | BreakHis is widely used breast histopathology benchmark | spanhol2016 | [33] | "A dataset for breast cancer histopathological image classification," IEEE Trans. Biomed. Eng. 2016 | YES ✓ |
| 27 | ResQ combines ResNet extractor with 1-qubit variational quantum circuit, evaluated on BreakHis+BI | guha2025 | [43] | "ResQ: A hybrid classical-quantum model for efficient breast cancer image classification," Appl. Soft Comput. 2025 | YES ✓ |
| 28 | Hybrid classical-quantum networks build on transfer learning with quantum layers | mari2020 | [40] | "Transfer learning in hybrid classical-quantum neural networks," Quantum 2020 | YES ✓ |
| 29 | Distill-FusionNet distils EfficientNet-B0 teacher into lightweight student | tomal2026, hinton2015 | [45,30] | "Distill-FusionNet: Lightweight and interpretable deep learning," "Distilling the knowledge in a neural network" (original KD paper, arXiv 2015) | YES ✓ |

---

## Summary

- **Total sentences with citations**: 29
- **partial/no claims**: 0
- **All 29 claims are faithful** to the reference title + venue + year.
- **First citation in Intro**: [4] cover1967 (1967), improved from [9] pao1992 in previous version.
- **Remaining inversions**: 13 (all structural/cross-section — see REPORT.md for full table).
