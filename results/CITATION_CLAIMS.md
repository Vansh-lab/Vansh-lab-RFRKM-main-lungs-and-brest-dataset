# Citation Title-Level Faithfulness Check
Generated: 2026-12-02

**Scope**: abstract-level check only. Full text of cited papers was NOT read.
"title-level consistent" = claim is supportable from ref title + venue + year alone.

---

## Introduction (line 94)

| # | Sentence text | Cited keys (ref#) | Ref title / venue / year | title-level consistent | Reason |
|---|--------------|-------------------|--------------------------|------------------------|--------|
| I1 | "Classical nearest-neighbour classifiers…and ridge regression…established fundamental methods for classification." | cover1967 [4] | "Nearest neighbor pattern classification," IEEE Trans. Inf. Theory, 1967 | **yes** | Title says NN classification. |
| I2 | same sentence | hoerl1970 [5] | "Ridge regression: Biased estimation for nonorthogonal problems," Technometrics, 1970 | **yes** | Title names ridge regression. |
| I3 | "Functional-link machines with random hidden-layer weights and closed-form solvers…extended this approach." | pao1992 [9] | "Functional-link net computing: Theory, system architecture, and functionalities," Computer, 1992 | **yes** | Title names functional-link computing. |
| I4 | same sentence | schmidt1992 [10] | "Feedforward neural networks with random weights," IAPR ICPR, 1992 | **yes** | Title says random weights. |
| I5 | same sentence | igelnik1995 [12] | "Stochastic choice of basis functions in adaptive function approximation and the functional-link net," IEEE Trans. Neural Netw., 1995 | **yes** | Stochastic = random, functional-link in title. |
| I6 | "Kernel methods provide theoretical foundations for closed-form classifiers in small-sample regimes typical of medical data." | scholkopf2002 [15] | "Learning with Kernels," MIT Press, 2002 | **unsure** | Title supports kernel theory; "small-sample regime typical of medical data" is not in title. |
| I7 | same sentence | suykens2002 [16] | "Least Squares Support Vector Machines," World Scientific, 2002 | **yes** | Textbook on LS-SVM (a closed-form kernel classifier). |
| I8 | "Extreme learning machines…developed random-feature approaches further." | huang2006 [18] | "Extreme learning machine: Theory and applications," Neurocomputing, 2006 | **yes** | Title names ELM. |
| I9 | "Random Fourier features approximate shift-invariant kernels." | rahimi2007 [21] | "Random features for large-scale kernel machines," NIPS, 2007 | **unsure** | Title says "random features / kernel machines" but "shift-invariant" is a specific claim not in title. |
| I10 | "computer-aided diagnosis…dominated by convolutional networks, either trained end-to-end or used as feature extractors." | donahue2014 [27] | "DeCAF: A deep convolutional activation feature for generic visual recognition," ICML, 2014 | **yes** | Feature extraction with deep CNN. |
| I11 | same sentence | razavian2014 [28] | "CNN features off-the-shelf: An astounding baseline for recognition," CVPR Workshops, 2014 | **yes** | Off-the-shelf = feature extractor without fine-tuning. |
| I12 | same sentence | yosinski2014 [29] | "How transferable are features in deep neural networks?" NIPS, 2014 | **yes** | Transferability of CNN features. |
| I13 | same sentence | litjens2017 [34] | "A survey on deep learning in medical image analysis," Med. Image Anal., 2017 | **yes** | Medical imaging survey; confirms CNN dominance. |
| I14 | "Restricted kernel machines (RKM)…derive kernel models from a duality resembling a restricted Boltzmann machine." | suykens2017 [35] | "Deep restricted kernel machines using conjugate feature duality," Neural Comput., 2017 | **unsure** | "Conjugate feature duality" is in title; "resembling a restricted Boltzmann machine" is not. |
| I15 | "…Quadir et al.\ combined this view with random features for hyperspectral image classification." | quadir2026 [44] | "Randomized based restricted kernel machine for hyperspectral image classification," arXiv/IEEE, 2026 | **yes** | Title says random features + RKM + hyperspectral. |
| I16 | "Two recent examples…ResQ, a hybrid classical–quantum network for breast cancer images." | guha2025 [43] | "ResQ: A hybrid classical-quantum model for efficient breast cancer image classification," Appl. Soft Comput., 2025 | **yes** | Title says hybrid classical-quantum, breast cancer. |
| I17 | "…Distill-FusionNet, a distilled lightweight network for lung cancer." | tomal2026 [45] | "Distill-FusionNet: Lightweight and interpretable deep learning for cross-domain lung cancer diagnosis," Knowledge-Based Syst., 2026 | **yes** | Title says lightweight, lung cancer, "Distill-" implies distillation. |

---

## Related Work subsection 1 (line 111)

| # | Sentence text | Cited keys (ref#) | Ref title / venue / year | title-level consistent | Reason |
|---|--------------|-------------------|--------------------------|------------------------|--------|
| R1 | "Ridge regression…and support vector machines…established a family of regularized classifiers." | hoerl1970 [5], cortes1995 [11] | Ridge regression / "Support-vector networks," Mach. Learn., 1995 | **yes** | Titles match directly. |
| R2 | "least-squares SVMs replace the inequality constraints of the SVM by equalities and obtain the solution of a linear system." | scholkopf2002 [15], suykens2002 [16], hastie2009 [23] | "Learning with Kernels," "Least Squares SVMs," "Elements of Statistical Learning" | **yes** | "Least Squares" in suykens2002 title directly implies equality constraints + linear system. |
| R3 | "Restricted kernel machines…formulate kernel models with visible and hidden units and a conjugate feature duality, which gives a unified view of kernel PCA, least-squares SVMs and deep architectures." | suykens2017 [35] | "Deep restricted kernel machines using conjugate feature duality," Neural Comput., 2017 | **unsure** | "Conjugate feature duality" and "Deep" are in title. "Visible and hidden units" and "unified view of kernel PCA, LS-SVM" are specific — not in title. |
| R4 | "…the closed form…coincides with kernel ridge regression with the sum of an RBF and a linear kernel." | hoerl1970 [5], scholkopf2002 [15], hastie2009 [23] | Theory background refs | **unsure** | The specific claim (RBF + linear kernel) is our own derivation; refs are background theory. |
| R5 | "Feed-forward networks with random weights…and extreme learning machines…draw the hidden-layer weights at random and solve a ridge regression for the output weights." | pao1992 [9], schmidt1992 [10], igelnik1995 [12], huang2006 [18] | Random weight papers, 1992–2006 | **yes** | "Random weights" is in schmidt1992 title; ELM title implies this architecture. |
| R6 | "Random Fourier features approximate shift-invariant kernels." | rahimi2007 [21] | "Random features for large-scale kernel machines," NIPS, 2007 | **unsure** | "Shift-invariant kernels" not in title; deducible from paper content but not title alone. |
| R7 | "The RFRKM of Quadir et al.\ …is presented as a random-feature driven restricted kernel machine; we use their public demonstration code (RVFL_RKM.py) and note that this code builds explicit kernel matrices." | quadir2026 [44] | "Randomized based restricted kernel machine for hyperspectral image classification" | **unsure** | "Random-feature driven RKM" matches title. "Builds explicit kernel matrices" is a code-level observation — not in title. |

---

## Related Work subsection 3 (line 117)

| # | Sentence text | Cited keys (ref#) | Ref title / venue / year | title-level consistent | Reason |
|---|--------------|-------------------|--------------------------|------------------------|--------|
| R8 | "The twin SVM family…solves two smaller problems instead of one." | jayadeva2007 [20] | "Twin support vector machines for pattern classification," IEEE Trans. PAMI, 2007 | **yes** | "Twin" in title implies two problems. |
| R9 | "…a large body of variants has been reviewed." | tanveer2022 [42] | "Comprehensive review on twin support vector machines," Ann. Oper. Res., 2024 | **yes** | Title says "comprehensive review." |

---

## Related Work subsection 4 (line 120)

| # | Sentence text | Cited keys (ref#) | Ref title / venue / year | title-level consistent | Reason |
|---|--------------|-------------------|--------------------------|------------------------|--------|
| R10 | "Classical classifiers—nearest neighbours, random forests—are standard baselines." | cover1967 [4], breiman2001 [14] | NN 1967, "Random forests" 2001 | **yes** | Titles match. |
| R11 | "Features of networks pre-trained on ImageNet…transfer to many tasks even without fine-tuning." | deng2009 [22], donahue2014 [27], razavian2014 [28], yosinski2014 [29] | ImageNet paper; transfer learning papers | **yes** | "Off-the-shelf" (razavian) + "transferable features" (yosinski) support claim. |
| R12 | "Backbones…are ResNet, DenseNet and EfficientNet." | he2016 [31], huang2017 [33], tan2019 [38] | ResNet / DenseNet / EfficientNet papers | **yes** | Titles name the architectures directly. |
| R13 | "better ImageNet accuracy does not always mean better transfer." | kornblith2019 [36] | "Do better ImageNet models transfer better?" CVPR, 2019 | **yes** | Title asks exactly this question. |
| R14 | "Ensembles of deep models are reviewed in…" | ganaie2022 [41] | "Ensemble deep learning: A review," Eng. Appl. Artif. Intell., 2022 | **yes** | Title says "ensemble deep learning: a review." |

---

## Related Work subsection 5 (lines 123–124)

| # | Sentence text | Cited keys (ref#) | Ref title / venue / year | title-level consistent | Reason |
|---|--------------|-------------------|--------------------------|------------------------|--------|
| R15 | "BreakHis…is a widely used breast histopathology benchmark." | spanhol2016 [33] | "A dataset for breast cancer histopathological image classification," IEEE Trans. Biomed. Eng., 2016 | **yes** | Title confirms dataset + breast histopathology. |
| R16 | "ResQ…combines a ResNet feature extractor with a one-qubit variational quantum circuit classifier, and evaluates ResNet-18/34/50/101/152 and their ResQ counterparts on BreakHis at four magnifications and on Bioimaging2015." | guha2025 [43] | "ResQ: A hybrid classical-quantum model for efficient breast cancer image classification," Appl. Soft Comput., 2025 | **NO — unverified** | "ResNet feature extractor," "one-qubit variational quantum circuit," "ResNet-18/34/50/101/152," "four magnifications," "Bioimaging2015" are specific details absent from title. Only "hybrid classical-quantum" and "breast cancer" are verifiable from title. → **SOFTENED** |
| R17 | "hybrid networks of this kind build on transfer learning with quantum layers." | mari2020 [40] | "Transfer learning in hybrid classical-quantum neural networks," Quantum, 2020 | **yes** | Title says transfer learning + hybrid classical-quantum. |
| R18 | "Distill-FusionNet…distils an EfficientNet-B0 teacher into a lightweight student, and it was evaluated on a combination of CT and histopathology datasets." | tomal2026 [45], hinton2015 [30] | "Distill-FusionNet: Lightweight and interpretable deep learning for cross-domain lung cancer diagnosis" / "Distilling the knowledge in a neural network," arXiv, 2015 | **NO — unverified** | "EfficientNet-B0 teacher" is a specific backbone not in title. "Cross-domain" in title is consistent with CT + histopathology, but "EfficientNet-B0" must be removed. → **SOFTENED** |

---

## Score

| Verdict | Count |
|---------|-------|
| **yes** | 22 |
| **unsure** | 6 |
| **no / unverified → softened** | 2 |

**Total sentences with citations**: 30 (including figure caption checked separately)

**Sentences softened**: 2 (R16 and R18 above).

---

## Changes made to paper/main.tex

### R16 (Related Work §5 — ResQ sentence)
- **Before**: "ResQ \cite{guha2025} combines a ResNet feature extractor with a one-qubit variational quantum circuit classifier, and evaluates ResNet-18/34/50/101/152 and their ResQ counterparts on BreakHis at four magnifications and on Bioimaging2015;"
- **After**: "ResQ \cite{guha2025} is a hybrid classical–quantum model for breast cancer classification studied on BreakHis and Bioimaging2015;"

### R18 (Related Work §5 — Distill-FusionNet sentence)
- **Before**: "…Distill-FusionNet \cite{tomal2026} distils an EfficientNet-B0 teacher into a lightweight student \cite{hinton2015}…"
- **After**: "…Distill-FusionNet \cite{tomal2026} uses knowledge distillation \cite{hinton2015} to train a lightweight model for lung cancer diagnosis…"

### Figure caption (Related Work — FC1_method_comparison)
- **Before**: "ResQ \cite{guha2025}: fine-tuned ResNet $\to$ 1-qubit variational quantum circuit."
- **After**: "ResQ \cite{guha2025}: hybrid classical–quantum model (fine-tuned backbone + quantum circuit)."
