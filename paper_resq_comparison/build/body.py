# -*- coding: utf-8 -*-
import re
P.urls = {i: r[4] for i, r in enumerate(REFS, 1)}
EQ = lambda n: '(%d)' % E[n]
def T(s):
    return re.sub(r'@(\w+)@', lambda m: str(E[m.group(1)]), s)

def rank_rows(idx, final_name='RFRKM-final (proposed)'):
    rows = TJ[idx]
    hdr = ['Rank', 'Model', 'Acc (%)', 'Sens.', 'Spec.', 'F1', 'AUC', 'RFRKM-final − model [95% CI]', '*p*_{H}']
    out = [hdr]; fills = {}
    for r in rows[1:]:
        out.append([x if x != '' else '–' for x in r])
        i = len(out) - 1
        if r[1].startswith('RFRKM-final'): fills[i] = GOLD
        elif r[1].startswith('RFRKM'): fills[i] = PALE
    return out, fills
RW = [520, 2350, 1300, 760, 760, 760, 700, 2350, 940]
RA = ['center', 'left', 'center', 'center', 'center', 'center', 'center', 'center', 'center']

def result_table(idx, cap):
    P.mode(1)
    P.table_caption(cap)
    rows, fills = rank_rows(idx)
    P.table(rows, RW, aligns=RA, fills=fills)
    P.para('', size=3, after=0, first=0, line=100)

# =============================== 1 INTRODUCTION ===============================
P.mode(2)
P.h1('1. Introduction')
P.body_p("Breast cancer is among the most frequently diagnosed cancers worldwide [1, 2], and histology slides are still read by eye, which is slow and differs from one pathologist to the next. Over the last decade, software for this task moved from hand-made texture descriptors to deep networks [3, 4]. Much of that move rests on transfer learning. Features learned on ImageNet [5] carry over to other image problems, whether they are read off a frozen network or the network is fine-tuned [6, 7]. A plain classifier on such features is a strong baseline, and Section 4.2 tests how strong. The backbones that people reuse are GoogLeNet [8], Inception-v3 [9], ResNet [10], DenseNet [11] and EfficientNet [12], and transformers [13, 14] and ConvNeXt [15] have joined them. Batch normalisation [16] and Adam [17] made fine-tuning on small sets routine. When classes are unbalanced, ROC and precision–recall curves [18] and the Matthews correlation coefficient [19] say more than accuracy alone.", first=False)
P.body_p("Breast histology followed the same path. BreakHis [20] gave the field a shared benchmark of 7,909 images from 82 patients. The BACH challenge [21] and the lymph-node study of Bejnordi et al. [22] showed what networks can do next to pathologists, and CNN classifiers [23, 24, 25, 26] and ensembles of them [27, 28] improved quickly. Recent papers report BreakHis accuracies between about 94% and 99.7% [29, 30, 31]. How much the protocol matters is visible in the ResQ paper [32] itself: its random-split accuracies of 98.5–99.8% drop to 84.8–95.0% when the images are split by patient. Leakage between images of one patient is a known problem in digital pathology [33], and recent BreakHis studies use patient-level splits [34, 35].")
P.body_p("In parallel, quantum machine learning has produced hybrid networks in which a pre-trained CNN feeds a small variational circuit [36, 37, 38, 39]. ResQ [32] is the most recent of them for breast histology. It puts a one-qubit circuit behind a ResNet and reports gains over the plain ResNet on BreakHis and BI. Whether such a gain comes from the quantum part is not obvious, since comparing quantum models with simple classical baselines needs care [40].")
P.body_p("On the kernel side, restricted kernel machines [41] give kernel models a hidden-unit view, random features approximate kernels with guarantees [42], and the randomised restricted kernel machine of Quadir and Tanveer [43], which we call RFRKM, joins the two in a head that is solved in closed form. It was built for hyperspectral images. As far as we know it has not been tried on histology, and it has not been set against ResQ. The pathology foundation models of the last two years [44, 45, 46, 47] add a second question: how much does the choice of features change such a comparison?")
P.body_p("We ask two things. First, on identical splits, is an RFRKM head on convolutional features more accurate than ResQ-50 and the ResNet-50 it is built on? Second, when seven standard classifiers get exactly the same features, splits and tuning budget, where does RFRKM stand? The contributions are these:")
P.contrib("(i)\tA same-split comparison of RFRKM with ResQ-50 and ResNet-50 on BreakHis and BI, set next to the accuracies printed in the ResQ paper (Sections 4.1 and 5).")
P.contrib("(ii)\tA same-feature comparison with seven standard classifiers, using paired bootstrap intervals, exact McNemar tests and Holm correction (Section 4.2).")
P.contrib("(iii)\tTests with pathology-model features (Phikon-v2) and with ten feature variants (Sections 4.4–4.6).")
P.contrib("(iv)\tA report of a duplicated BreakHis patient, a kernel ablation with a runtime study, and a public code release (Sections 3.3, 4.7 and Code availability).")
P.body_p("Fig. 1 gives an overview of the whole study. Section 2 reviews related work, Section 3 describes the method with every formula we use, Section 4 gives results and discussion, Section 5 compares RFRKM with ResQ in detail (Tables 12 and 13, Fig. 18), and Section 6 concludes.", first=True)

full_fig(1, 5.7, "**Fig. 1.** Overview of the study. BreakHis and BI images go through a patient-wise split with a duplicate check, are turned into features (frozen or fine-tuned convolutional networks, their fusion, or Phikon-v2), standardised with training statistics, and classified by RFRKM or by seven standard classifiers tuned on validation data; each run is tested once. ResQ-50 and ResNet-50 are trained end to end on the same splits.")
P.mode(2)
P.body_p('Reading Fig. 1 from top left: every stage up to the split is shared by all models, which is what makes the same-feature comparison fair; the classifier heads differ only in stage 4. The dashed box at the bottom left marks the end-to-end baselines, which skip feature extraction and meet the other models again only in the result analysis.', first=False)

# =============================== 2 RELATED WORK ===============================
P.h1('2. Related work')
P.h2('2.1. Deep features and transfer learning for breast histology')
P.body_p("Networks pre-trained on ImageNet give features that transfer [6, 7], although a better ImageNet score does not always mean better transfer [6]. Surveys of deep learning in medical imaging [4] and in computational histopathology [48] cover this ground. On histology, fine-tuned or frozen pre-trained CNNs were used for tissue classification [25] and for breast cytology [26], and several groups compared them on BreakHis [23, 24, 49]. Mixed pipelines did well too: a fully convolutional network with a Bi-LSTM [50] and deep features with an SVM or random forest [51] both reported BreakHis results. More recent BreakHis work adds attention and residual designs [29, 30], a Swin-transformer model [52] that handles all magnifications at once [31], and ensembles of CNNs [28]; the general case for ensembles is reviewed in [27]. Our fused feature vector is a feature-level version of such an ensemble, built from ResNet [10], DenseNet [11] and EfficientNet [12].", first=False)
P.h2('2.2. Pathology foundation models')
P.body_p("Slide classifiers trained with weak labels [53, 54] avoid tile-level annotation, and encoders trained without labels on millions of histology tiles [44, 45, 46] give features that need no fine-tuning; the training recipes include DINO [55] and masked autoencoders [56]. Several benchmarks now compare these encoders [57, 58], and general models such as Atlas [59] keep appearing. Phikon-v2 [47] is a ViT-L [14] trained on histology tiles with the DINOv2 recipe [60]. We use it frozen. Its licence is non-commercial, which limits use outside research.", first=False)
P.h2('2.3. Restricted kernel machines, random features and RVFL')
P.body_p("Restricted kernel machines [41] describe kernel models with visible and hidden units; the conjugate-feature duality behind them links kernel PCA, least-squares SVMs and deeper models. Random features approximate a kernel with provable error bounds [42], and randomised networks such as RVFL [61] solve a ridge problem for the output weights. RFRKM [43] combines the two: a random feature layer followed by a restricted kernel machine head that is solved in closed form. The same group has since extended restricted kernel machines to one-class learning [62], class-informed weighting [63] and multiview data [64], and RVFL ensembles have been studied [65]. Twin SVMs [66] are close in spirit, since they also solve small problems on fixed features, but they are not part of our comparison.", first=False)
P.h2('2.4. Hybrid classical–quantum networks and ResQ')
P.body_p("Quantum feature maps [67] came first. Variational circuits [68, 69, 70, 71] then made hybrid models practical on noisy hardware [72, 73], with the training problems of barren plateaus [74] and with the parameter-shift rule for gradients [75]. Parameterised circuits were studied as models of their own [76, 77], their expressibility was quantified [78], a small circuit was run as an artificial neuron on real hardware [79], layerwise training was proposed against vanishing gradients [80], and quantum layers were used as convolutions [81] or inside hybrid convolutional networks [82]. The step to transfer learning, a pre-trained CNN followed by a small circuit, was taken by Mari et al. [36] and applied to mammograms [37] and to histology [38, 39, 83]. Newer hybrid networks keep targeting breast images [84, 85]. ResQ [32] belongs to this line: it replaces the last ResNet layer by a one-qubit circuit and reports better results than the plain ResNet. It is the comparator of this study.", first=False)

# =============================== 3 METHODOLOGY ===============================
P.h1('3. Methodology')
P.h2('3.1. End-to-end framework')
P.body_p("The study runs in five stages (Fig. 1): input images of BreakHis and BI, data preparation (patient-wise split, duplicate-patient check, standardisation with training statistics), the dataset split, learning (feature sources, closed-form learning and classifier heads), and the final model with its result analysis. ResQ-50 and ResNet-50 enter as end-to-end baselines on the same splits. Section 3.2 gives the RFRKM head, 3.3 the data, 3.4 the features, 3.5 the compared models, 3.6 the protocol and 3.7 the metrics and tests.", first=False)
P.mode(2)
P.h2('3.2. RFRKM: formulation and implementation')
P.body_p("An image is mapped to a feature vector that is standardised with training statistics only, *x̃*_{j} = (*x*_{j} − *μ*_{j}^{tr})/*s*_{j}^{tr} (Eq. %d). RFRKM [43] first draws a random hidden layer, *H*_{1} = *φ*(*XW*_{1} + *b*_{1}) with *W*_{1} fixed and uniform on [−1, 1] (Eq. %d), and works with the augmented representation *z*(*x*) = [*x*, *ψ*(*x*)], whose Gram matrix is the sum of a linear kernel Ω = *XX*^{⊤} and a kernel part Ω̂ = *ψ*(*X*)*ψ*(*X*)^{⊤} = 𝒦(*X*, *X*) (Eq. %d)." % (E['std'], E['rf'], E['aug']), first=False)
P.eq(E['std'] - 1, E['std']); P.eq(E['rf'] - 1, E['rf']); P.eq(E['aug'] - 1, E['aug'])
P.body_p("With one-hot targets *y*_{i} and errors *ζ*_{i}, the restricted-kernel-machine primal problem is Eq. %d, with tuning parameters *η*, *λ* > 0. The Fenchel–Young inequality (Eq. %d) introduces hidden variables *h*_{i} and gives the lower bound *f̂* of Eq. %d." % (E['primal'], E['fy'], E['fhat']), first=False)
P.eq(E['primal'] - 1, E['primal']); P.eq(E['fy'] - 1, E['fy']); P.eq(E['fhat'] - 1, E['fhat'])
P.body_p("Setting the derivatives of *f̂* to zero gives the stationarity conditions of Eq. %d; substituting the second into the first yields the dual linear system whose solution is Eq. %d, with *H* = [*h*_{1}, …, *h*_{N}]^{⊤}. A test sample *x* is assigned to the class with the largest score (Eq. %d). Quadir and Tanveer print the linear term as *x*_{j}*x* in their prediction equation; we write it as *x*_{j}^{⊤}*x*, which is what their code computes." % (E['stat'], E['dual'], E['predT']), first=False)
P.eq(E['stat'] - 1, E['stat']); P.eq(E['dual'] - 1, E['dual']); P.eq(E['predT'] - 1, E['predT'])
P.body_p("**Implementation.** The public code (RVFL_RKM.py) uses the Gaussian kernel with *σ* as a squared bandwidth and the matrix of Eq. %d, solves Eq. %d with *C* = *η* and *c*_{1} = *λ*, and scores a sample by Eq. %d, so that only *λ* = *C c*_{1} and *σ* matter. The predicted class is the arg max of the scores, and *s*(*x*) = *f*_{1}(*x*) − *f*_{0}(*x*) is the decision score for ROC and precision–recall curves (Eq. %d). Our implementation (src/rfrkm.py) changes only the numerics (a linear solve instead of an explicit inverse, label mapping, raw scores, blockwise kernels); its predictions are identical to those of the original in all 32 verification runs, with a maximum relative score difference of 1.1×10^{−11}." % (E['kern'], E['beta'], E['score'], E['dec']), first=False)
P.eq(E['kern'] - 1, E['kern']); P.eq(E['beta'] - 1, E['beta']); P.eq(E['score'] - 1, E['score']); P.eq(E['dec'] - 1, E['dec'])

P.body_p("Fig. 2 shows the head as a pipeline: standardised features are optionally scaled, the sum of an RBF and a linear kernel is formed, and the dual weights follow from one linear solve.", first=True)
full_fig(2, 6.9, "**Fig. 2.** The RFRKM head. Standardised features are optionally scaled by 1/√*d* (RFRKM-scaled), a sum of an RBF kernel and a linear kernel is formed, and the dual weights follow from one linear solve. Only *λ* = *C c*_{1} matters. RFRKM-final picks RFRKM or RFRKM-scaled on validation data.")
P.mode(2)
P.body_p('In Fig. 2 the feature matrix *X* optionally passes through the 1/√*d* scaling (dashed box); it then feeds an RBF kernel and a linear kernel whose sum is the kernel matrix *K*, and the solve block applies Eq. (11) with the one-hot labels *Y*. The score *f*(*x*) = *k*(*x*, *X*)*β* decides between benign and malignant. There is no iterative training: the head is one linear system.', first=False)
P.mode(2)
P.body_p("**RFRKM-scaled.** For standardised features the diagonal of the linear term *XX*^{⊤} equals *d* (2,048 for ResNet-50 features), and its off-diagonal entries are of the order of *d* times a correlation, while the RBF term is bounded by one. On the BI training features the mean absolute off-diagonal entry of *XX*^{⊤} was 285 while RBF values were at most 1, and the Frobenius norm of the RBF matrix was about 0.1%% of that of *XX*^{⊤}. The sum is then practically the linear kernel and *σ* has little effect. We therefore also evaluate RFRKM-scaled, which multiplies the standardised features by 1/√*d* before building the kernels (Eq. %d); this keeps the model unchanged but makes the two terms comparable. It is our addition and is not part of [43]." % E['scaled'], first=False)
P.eq(E['scaled'] - 1, E['scaled'])
P.body_p("**Choosing between the variants.** The rule was fixed before the main experiments and uses validation data only (Fig. 3): in each run, the variant with the higher mean validation accuracy is called RFRKM-final; if the two differ by 0.5 points or less, the higher validation ROC-AUC decides; an exact tie goes to the original. RFRKM-final thus draws on 120 validation-scored configurations (60 per variant), twice the budget of each baseline. The test data never enter this rule.", first=False)
P.body_p("**Complexity.** Building *K* costs *O*(*N*²*d*), solving the system *O*(*N*³), storing *K* takes 8*N*² bytes in double precision, and inference needs the stored training matrix and costs *O*(*Nd*) per test sample (Eq. %d). For BI and BreakHis (*N* ≤ 5,000) this is negligible compared with feature extraction; at larger *N* the code builds the kernel in blocks." % E['cplx'], first=False)
P.eq(E['cplx'] - 1, E['cplx'])
col_fig(3, 3.45, "**Fig. 3.** Rule for choosing between RFRKM and RFRKM-scaled (RFRKM-final), using validation data only.")
P.mode(2)
P.body_p('Fig. 3 is the decision rule as a flowchart. Both variants are tuned with 60 configurations; the variant with the higher validation accuracy is taken, validation AUC is consulted when the two accuracies are within 0.5 points, the original RFRKM is kept if neither is clearly better, and the chosen model is evaluated once on the test data.', first=False)

# ---------- 3.3 datasets
P.h2('3.3. Datasets, splits and a duplicated patient')
P.body_p("BreakHis [20] has 7,909 images at four magnifications from 82 patients (Table 1; Fig. 4). We use five patient-wise splits (about 60/20/20% of patients for training, validation and test, the same patients at all magnifications), giving 20 runs per model. Bioimaging2015 (BI) is the second data set of ResQ [32]; its Normal and Benign classes form the non-cancerous group and In-situ and Invasive carcinoma the cancerous group. We pool all 285 images and split them by stratified 5-fold cross-validation (seed 0), with 20% of each training part held out for validation (Fig. 5). This follows the number of folds of the ResQ paper; its fold lists are not available.", first=False)
P.table_caption("**Table 1.** Data sets and evaluation protocols. Both tasks are binary (benign versus malignant).")
P.table([['', 'BreakHis [20]', 'BI (Bioimaging2015)'],
         ['Images', '7,909', '285 (pooled)'],
         ['Patients', '82', 'not available'],
         ['Magnification', '40×, 100×, 200×, 400×', '200×'],
         ['Evaluation', '5 patient-wise splits × 4 magnifications = 20 runs', 'stratified 5-fold CV'],
         ['Validation', 'about 20% of patients', '20% of each training part'],
         ['Test use', 'once per run', 'once per fold'],
         ['Known issue', 'patient 14-13412 stored twice', 'no patient identifiers']],
        [1150, 2050, 1840], aligns=['left', 'center', 'center'], size=7.5)
P.para('', size=3, after=0, first=0, line=100)
full_fig(4, 6.1, "**Fig. 4.** Example BreakHis images at the four magnifications: benign adenosis (top) and malignant ductal carcinoma (bottom).")
P.mode(2)
P.body_p('Fig. 4 shows why magnification is treated as a separate task: the same two tissue types look very different at 40× and 400×, from tissue architecture to single nuclei, and our 20 runs per model cover all four scales.', first=False)
full_fig(5, 6.1, "**Fig. 5.** Evaluation protocol on BI: stratified 5-fold cross-validation; in each round four folds form the training and validation data (20% held out for validation, 60 configurations tuned), and the remaining fold is evaluated once.")
P.mode(2)
P.body_p('Each of the five folds in Fig. 5 is the test fold once; the other four folds are split into training and validation parts, 60 configurations are tuned on the validation part, and the five test accuracies are averaged. With only 285 images one fold holds 57 images, so a single image changes the fold accuracy by about 1.8 points.', first=False)
P.mode(2)
P.body_p("**A duplicated patient in BreakHis.** The identifier 14-13412 occurs both in the ductal carcinoma and in the lobular carcinoma folder (Fig. 6). The two folders hold 123 images each with identical network features (pixel identity was verified on a sample pair), although the files differ byte-wise, so an MD5 check does not find them. Our splits treated them as two patients: in split 0 one copy was in validation and the other in test, and in split 3 one copy was in training and the other in validation (Fig. 7). All BreakHis test results on splits 0–4 therefore exclude, for every model, the 123 test images of split 0 that had a copy in validation. Hyperparameters and early stopping of the original runs still used the affected validation sets.", first=False)
full_fig(6, 5.0, "**Fig. 6.** Duplicated patient 14-13412. The same 123 images are stored in the ductal-carcinoma and the lobular-carcinoma folder (example pair shown). A patient-wise split can then place one copy in training or validation and the other in test. We remove the test copies from all results.")
P.mode(2)
P.body_p('Fig. 6 shows the three facts about patient 14-13412: the two folders hold the same 123 images (left), the image pair is pixel-identical although the file bytes differ, so an MD5 check misses it (middle), and the effect on our splits and the fix are listed on the right (for seeds 0 and 3 copies sat in different parts; seeds 5–9 treat the patient as one).', first=False)
full_fig(7, 6.0, "**Fig. 7.** Patient-wise split of BreakHis with the duplicate check. Patient 14-13412 is stored in two folders; test copies are removed from all results.")
P.mode(2)
P.body_p('Fig. 7 gives the corrected pipeline: images are grouped by patient, patients are split 60/20/20 into training, validation and test, the duplicate patient is merged or its test copies are dropped, and five splits times four magnifications give the 20 runs per model.', first=False)

# ---------- 3.4 features
P.mode(2)
P.h2('3.4. Feature variants')
P.body_p("The pre-registered variants are frozen ResNet-50, EfficientNet-B0 and DenseNet-121 [10, 11, 12]; ResNet-50 and DenseNet-121 fine-tuned inside every run on its training images, with basic or stronger augmentation; and concatenations such as the headline feature **z** = [*f*_{RN50}^{ft}; *f*_{DN121}^{ft}; *f*_{EN-B0}] (Fig. 8, Table 8). Fine-tuning minimises the cross-entropy with SGD (learning rate 10^{−3}, momentum 0.9, batch 16, at most 30 epochs, early stopping on validation loss with patience 5) and a step schedule *η*_{e} = *η*_{0} *γ*^{⌊*e*/7⌋}, *γ* = 0.1 (Eq. %d), implemented in PyTorch [86]. The headline variant per data set is the one with the highest mean validation accuracy of RFRKM-final; on both data sets this was the fused setting above. Phikon-v2 [47], a ViT-L network [14] pre-trained on histology tiles, is used frozen (1,024-dimensional features); it was added after the convolutional results were seen." % E['ce'], first=False)
P.eq(E['ce'] - 1, E['ce'])
P.mode(1)
P.body_p('In Fig. 8 the image goes to three frozen CNNs, two fine-tuned CNNs and Phikon-v2; the three marked inputs are concatenated into the fused (headline) feature vector, and every variant is given both to RFRKM and to the standard classifiers.', first=False)
full_fig(8, 5.5, "**Fig. 8.** Feature variants. Three of them (fine-tuned ResNet-50, fine-tuned DenseNet-121 and frozen EfficientNet-B0) are fused into the headline setting. Every variant is given to RFRKM and to the standard classifiers.")

# ---------- 3.5 compared models
P.mode(2)
P.h2('3.5. Compared models')
P.body_p("The classifiers that share our features are the SVM with RBF or linear kernel (Eq. %d, with *k*(*x*, *x'*) = exp(−*γ*‖*x* − *x'*‖²) for the RBF case), ridge regression to one-hot targets (Eq. %d), logistic regression (Eq. %d), *k*-nearest neighbours (Eq. %d), a random forest of *B* trees (Eq. %d) and an RVFL network with direct input links (Eq. %d) [61]; each, like RFRKM and RFRKM-scaled, gets 60 randomly drawn configurations (Table 2) and is selected on validation data." % (E['svm'], E['ridge'], E['logreg'], E['knn'], E['rf_eq'], E['rvfl']), first=False)
for n in ('svm', 'ridge', 'logreg', 'knn', 'rf_eq', 'rvfl'):
    P.eq(E[n] - 1, E[n])
P.body_p("**ResQ-50 and ResNet-50.** ResQ [32] replaces the last layer of ResNet by a linear–ReLU–linear block that outputs one scalar *θ*, which sets the angle of a rotation on a single qubit; the circuit is *R*_{y}(*θπ*/2)*H*|0⟩, the output is the expectation of the Pauli-*Z* operator, and gradients use the parameter-shift rule with *r* = 1/2 (Eqs. %d and %d). Fig. 18 contrasts it with the RFRKM head. We follow the ResQ code (SGD, StepLR(7, 0.1), batch 64) with early stopping (patience 20, at most 100 epochs) instead of 500 epochs, and a fast simulator of the one-qubit circuit that draws from the same distribution; the classical ResNet-50 is trained the same way." % (E['resq1'], E['resq2']), first=False)
P.eq(E['resq1'] - 1, E['resq1']); P.eq(E['resq2'] - 1, E['resq2'])
P.mode(2)

# ---------- 3.6 protocol
P.mode(2)
P.h2('3.6. Protocol and tuning')
P.body_p("Every model draws 60 configurations from the search space of Table 2, is fitted on the training part, and the configuration with the highest validation accuracy is kept; the test fold is evaluated once. RFRKM-final selects between two such searches (Section 3.2). Test results of earlier frozen-feature runs were seen before the variants were designed, and test results of the convolutional variants were seen before Phikon-v2 was added; the choice of every setting uses validation data only, and all variants are reported.", first=False)

alg_steps = [
 "**Algorithm 1.** Training and testing of RFRKM-final for one run.",
 "**Input:** standardised features and labels of the training, validation and test parts; grids for *C*, *c*_{1}, *σ*.",
 "1.  **for** each variant *v* in {RFRKM, RFRKM-scaled} **do**",
 "2.      if *v* is scaled: multiply the features by 1/√*d* (Eq. %d).",
 "3.      **for** 60 configurations (*C*, *c*_{1}, *σ*) **do**",
 "4.          build *K* (Eq. %d) and solve *β* (Eq. %d) on the training part;",
 "5.          record the validation accuracy and AUC.",
 "6.      keep the best configuration of *v*.",
 "7.  choose *v*^{*} by validation accuracy (AUC if within 0.5 points; original if tied): this is RFRKM-final.",
 "8.  refit *v*^{*} on the training part and compute *f*(*x*) (Eq. %d) on the test part.",
 "**Output:** class *ŷ*(*x*) and score *s*(*x*); Acc, Sens, Spec, F1, AUC (Eqs. %d, %d).",
]
alg_steps[3] = alg_steps[3] % E['scaled']; alg_steps[5] = alg_steps[5] % (E['kern'], E['beta'])
alg_steps[9] = alg_steps[9] % E['score']; alg_steps[10] = alg_steps[10] % (E['metrics'], E['auc'])
abox = parse_xml('<w:tbl %s><w:tblPr><w:tblW w:w="5040" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid><w:gridCol w:w="5040"/></w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="5040" w:type="dxa"/><w:tcBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr></w:tc></w:tr></w:tbl>' % nsdecls('w'))
atc = abox.find('.//' + qn('w:tc'))
for k, s in enumerate(alg_steps):
    cell_par(atc, s, 8, after=20 if k else 40)
P._add(abox)
P.para('', size=3, after=0, first=0, line=100)

P.table_caption("**Table 2.** Search spaces (60 sampled configurations per model). Gold shading marks the RFRKM family.")
P.table([['Model', 'Search space'],
         ['RFRKM, RFRKM-scaled', '*C* ∈ {10^{−6},…,10^{4}}, *c*_{1} ∈ {10^{−6},…,10^{2}}, *σ* ∈ {2^{−4},…,2^{14}}'],
         ['SVM-RBF', '*C* loguniform [10^{−2}, 10^{4}], *γ* loguniform [10^{−6}, 10^{−1}]'],
         ['SVM-linear, LogReg', '*C* loguniform [10^{−6}, 10^{2}]'],
         ['Ridge', '*α* loguniform [10^{−3}, 10^{6}]'],
         ['RandomForest', 'trees {100, 200, 300, 500}, depth {none, 5, 10, 20, 40}, max features {√, log₂, 0.1, 0.3}, min leaf {1, 2, 4}'],
         ['KNN', '*k* ∈ {1, 3,…,31}, weights {uniform, distance}, metric {euclidean, manhattan}'],
         ['RVFL', 'hidden units {64,…,2048}, activation {sigmoid, tanh, ReLU}, *λ* ∈ {10^{−6},…,10^{4}}']],
        [1250, 3790], aligns=['left', 'left'], fills={1: PALE}, size=7.5)
P.para('', size=3, after=0, first=0, line=100)

# ---------- 3.7 metrics & statistics
P.h2('3.7. Metrics and statistical tests')
P.body_p("We report mean accuracy over runs, sensitivity, specificity, precision, F1 (Eq. %d) and the ROC-AUC (Eq. %d), with malignant as the positive class; ROC and precision–recall curves use the score *s*(*x*) [18]. ResQ also reports the Matthews correlation coefficient [19]; we compare accuracy, F1 and AUC only. For each comparison with RFRKM-final we give the difference of pooled test accuracy, Δ, with a paired percentile bootstrap 95%% interval (10,000 resamples of test images, *u*_{t} ∈ {0, 1} being the correctness of a model on test image *t*; Eq. %d) and an exact McNemar test (Eq. %d), where *b* and *c* count the images that only RFRKM-final or only the other model classifies correctly. The *p*-values of one table are corrected by Holm's step-down rule (Eq. %d, *m* tests, ordered *p*_{(1)} ≤ … ≤ *p*_{(*m*)}); it is denoted *p*_{H}. Friedman and Nemenyi tests, used in [32], rank models over many data sets and are criticised for pairwise conclusions [87]; with two data sets we use paired tests on identical images instead. Images of one patient are correlated and BreakHis images enter several splits, so intervals and *p*-values are optimistic and are indicative only (Fig. 9)." % (E['metrics'], E['auc'], E['delta'], E['mcn'], E['holm']), first=False)
for n in ('metrics', 'auc', 'delta', 'mcn', 'holm'):
    P.eq(E[n] - 1, E[n])
full_fig(9, 6.0, "**Fig. 9.** Statistical analysis: pooled paired bootstrap of the accuracy difference, exact McNemar test and Holm correction within each table.")
P.mode(2)
P.body_p("Fig. 9 summarises the testing chain: per-run test predictions are pooled, a paired bootstrap gives the 95% interval of the accuracy difference, an exact McNemar test gives a *p*-value, and Holm's correction is applied within each table before a difference is called significant at 0.05.", first=False)

# =============================== 4 RESULTS ===============================
P.mode(2)
P.h1('4. Results and discussion')
P.h2('4.1. Comparison with ResQ on identical splits')
P.body_p("On BreakHis (Table 3, Fig. 10) RFRKM-final reaches a mean accuracy of 87.80% over the 20 runs. That is 0.94 points above ResQ-50 (95% CI [0.28, 1.61], *p*_{H} = 0.026) and 1.17 points above the classical ResNet-50 (95% CI [0.54, 1.82], *p*_{H} = 0.002); neither interval contains zero. RFRKM-scaled (87.84%) and plain RFRKM (87.54%) are within 0.3 points of RFRKM-final. On BI (Table 4) our re-runs of ResQ-50 and ResNet-50 reach only 60.00% and 65.26%, so the gaps of 28.4 and 23.2 points are huge. The ResQ paper prints 87.04 ± 1.60% and 83.33 ± 4.24% for its own 5-fold runs, and we do not read our BI gap as evidence of superiority. A likely cause is under-training: with about three optimiser steps per epoch and a learning rate cut tenfold every seven epochs, the networks see few updates.", first=False)
result_table(2, "**Table 3.** BreakHis, pre-registered fused features, patient-wise splits (20 runs; duplicate test copies removed). Rank (1 = best) is by mean test accuracy among the models listed here; ties share a rank. In the earlier ten-model ranking RFRKM-final was 6th; the five classifiers above it (RVFL 89.46%, RandomForest 89.37%, Ridge 89.35%, SVM-RBF 89.06%, SVM-linear 88.63%) are not listed because their per-metric results are not stored with the project files. Differences are paired, in pooled accuracy points, against RFRKM-final (not computed for the two variants). ResQ-50 and ResNet-50 are end-to-end networks on the same splits; all other rows share one feature set. Gold shading marks RFRKM-final; pale gold marks the other RFRKM variants.")
result_table(3, "**Table 4.** BI, pre-registered fused features, 5-fold cross-validation (285 images). Rank (1 = best) is by mean test accuracy among the models listed here; ties share a rank. In the earlier ten-model ranking RFRKM-final was 3rd; four models above or between those listed are not shown. Paired differences are against RFRKM-final (not computed for RFRKM-scaled; the plain RFRKM row is not available for this setting). The ResQ paper prints 87.04% (ResQ-50) and 83.33% (ResNet-50) on its own folds.")

# ---- 4.3 classifiers
P.mode(2)
P.h2('4.2. Same features: RFRKM against standard classifiers')
P.body_p("Next to the standard classifiers the picture is more modest. On BreakHis, Ridge, RVFL, RandomForest, SVM-RBF and SVM-linear are all significantly more accurate than RFRKM-final. RFRKM-final beats KNN by 0.82 points (*p*_{H} = 0.045) and is level with logistic regression (Table 3). It ranks 6th of 8. A good part of its advantage over ResQ-50 therefore comes from the features, not from RFRKM alone. On BI none of the classifiers differs significantly from RFRKM-final (Table 4): Ridge is 0.35 points lower, logistic regression and random forest 1.75 points lower, and KNN 3.86 points lower (*p*_{H} = 0.366).", first=False)

# ---- 4.4 magnification
P.h2('4.3. Results by magnification')
P.body_p("Table 5 splits the BreakHis accuracy by magnification and Fig. 10 plots it. With fused features RFRKM-final is second at 100× and 400× and third at 40× and 200× among the five listed models; with Phikon-v2 features it is first among the three listed models at every magnification. Fig. 11 summarises the ranked rows of Tables 3, 4, 6 and 7 in four panels.", first=False)
full_fig(11, 6.3, "**Fig. 10.** Test accuracy by magnification for the methods listed in Table 5. Each panel uses only the values reported in its source table; higher is better.")
P.mode(2)
P.body_p('Fig. 10 shows that all methods follow the same pattern across magnifications: 200× is the lowest point for RFRKM-final, ResQ-50, ResNet-50 and logistic regression, and 100× and 400× are the highest with fused features. The ordering of the methods changes from one magnification to the next, which is why the means over the magnifications (Table 3) rather than single points carry the comparison.', first=False)
P.mode(1)
P.table_caption("**Table 5.** BreakHis: accuracy (%) by magnification (5 splits each). Parenthetic ranks are within each magnification block; higher accuracy ranks first. Gold shading marks RFRKM-final.")
mrows = [['Model', '40×', '100×', '200×', '400×']]
mrows.append([('Pre-registered fused CNN features', 5)])
for r in TJ[4][1:]: mrows.append(r)
mrows.append([('Frozen Phikon-v2 features', 5)])
for r in TJ[7][1:]: mrows.append(r)
fm = {i: GOLD for i, r in enumerate(mrows) if r[0] == 'RFRKM-final'}
fm.update({1: 'EDEDED', 7: 'EDEDED'})
P.table(mrows, [3300, 1700, 1700, 1700, 1700], aligns=['left'] + ['center'] * 4, fills=fm, size=7.5)
P.para('', size=3, after=0, first=0, line=100)

# ---- 4.5 phikon
P.mode(2)
P.h2('4.4. Pathology-model features (Phikon-v2)')
P.body_p("Validation accuracy preferred Phikon-v2 alone on both data sets (Table 8). On BI (Table 6) RFRKM-final has the highest mean accuracy, 91.23%; the difference to SVM-RBF is +0.70 points (95% CI [−1.75, 3.16], *p*_{H} = 0.774), that is two images of 285, and only RandomForest and KNN are significantly lower. On BreakHis (Table 7) RFRKM-final improves from 87.80% to 88.70%, but most other classifiers gain more: SVM-RBF (90.75%), KNN (90.65%), SVM-linear (90.48%), Ridge (90.39%), RVFL (90.27%), logistic regression (89.56%) and RandomForest are significantly better than RFRKM-final, which ranks 8 of 8 classifiers. The ResQ rows use no pathology pre-training, so their gap to any Phikon-v2 row mixes feature and head effects.", first=False)
result_table(5, "**Table 6.** BI, frozen Phikon-v2 features, 5-fold cross-validation. Rank (1 = best) is by mean test accuracy among the models listed; ties share a rank. Paired differences are against RFRKM-final (not computed for RFRKM-scaled; the plain RFRKM row is not available for this setting). Gold shading marks RFRKM-final; pale gold the other variants.")
full_fig(12, 5.2, "**Fig. 11.** Mean test accuracy for the ranked rows reported in Tables 3, 4, 6 and 7. Panels show the four reported dataset–feature settings; blank or unranked variants are not inferred.")
P.mode(2)
P.body_p('Fig. 11 plots the mean accuracies of Tables 3, 4, 6 and 7 as ranked bars. The RFRKM family (gold) is at the top in panels (b) and (c) and in the upper part of panels (a) and (d), the end-to-end networks are at the bottom, and in panel (b) the very low ResQ-50 and ResNet-50 bars reflect our BI re-runs discussed in Section 4.1.', first=False)
P.mode(1)
result_table(6, "**Table 7.** BreakHis, frozen Phikon-v2 features, patient-wise splits (20 runs; duplicate copies removed). Rank is by mean test accuracy among the models listed; in the earlier ten-model comparison RFRKM-final was 8th and the classifiers above it are not listed (see text). Differences are against RFRKM-final (not computed for the RFRKM variants).")
P.mode(2)
P.body_p("Fig. 12 shows the paired differences with their intervals: positive values favour RFRKM-final, and intervals that cross zero are inconclusive. With fused features on BI this holds for Ridge, logistic regression and random forest, and with Phikon-v2 features for SVM-RBF; after Holm correction only RandomForest and KNN differ significantly there. Fig. 13 gives the mean ROC-AUC (0.97 for RFRKM-final on both data sets with Phikon-v2 features, and 0.92–0.93 for ResQ-50 and ResNet-50 on BreakHis), and Fig. 14 sensitivity and specificity: on BreakHis the end-to-end networks have sensitivities of 91.1% and 91.8% and specificities of 78.0% and 76.0%, and RFRKM-final with fused features has 91.8% and 79.2%, so its gain comes mainly from a slightly higher specificity.", first=False)
full_fig(13, 5.3, "**Fig. 12.** Paired accuracy difference, RFRKM-final minus each comparator, with the 95% intervals reported in Tables 3, 4, 6 and 7. Positive values favour RFRKM-final; intervals crossing zero are inconclusive.")
P.mode(2)
P.body_p('In Fig. 12 each marker is the paired difference with its 95% interval; filled markers have intervals that exclude zero and hollow markers have intervals that include it. Panel (a) shows the two significant gains over ResQ-50 and ResNet-50 on BreakHis; panels (b) and (c) show that the standard classifiers are mostly level with RFRKM-final on BI, and panel (d) repeats the ResQ comparison with Phikon-v2 features (+2.02 and +2.25 points).', first=False)
full_fig(14, 5.2, "**Fig. 13.** Mean ROC-AUC for the ranked rows of Tables 3, 4, 6 and 7. These are table-reported per-run means, not pooled ROC curves.")
P.mode(2)
P.body_p('Fig. 13 repeats the ranking with the ROC-AUC. The RFRKM family and logistic regression have the highest AUC with fused features on BreakHis, and on BI with Phikon-v2 features RFRKM-final and RFRKM-scaled share the top value 0.973; the end-to-end networks are lowest in every panel.', first=False)
full_fig(15, 5.0, "**Fig. 14.** Sensitivity and specificity reported for the ranked rows of Tables 3, 4, 6 and 7. Cell values are percentages; rows follow each source table.")
P.mode(2)
P.body_p('The heat maps of Fig. 14 give the two error types separately (darker is higher). On BI with fused features the end-to-end networks miss many cancers (sensitivity 56.8% and 45.4%); on BreakHis they find nearly all cancers but misclassify about a fifth to a quarter of the benign images (specificity 76.0–78.0%).', first=False)

# ---- 4.6 additional splits
P.mode(2)
P.h2('4.5. Additional patient-wise splits')
P.body_p("Five further splits (seeds 5–9, the duplicated patient treated as one) were drawn after the results above and used once with Phikon-v2 features. The images and patients are the same, so this is a repetition with new partitions, not an independent validation. RFRKM-final again ranks 7 of 7 classifiers (90.75%, against 91.83% for RVFL, the best); RVFL, Ridge and SVM-RBF are significantly better. The higher level of all models than on splits 0–4 reflects the partitions and should not be read as an improvement. A 1/√*d* normalisation of the features, checked on validation data beforehand, was not used (91.45% against 91.56% validation accuracy). ResQ and random forest were not run on these splits.", first=False)

# ---- 4.7 feature variants
P.h2('4.6. All feature variants')
P.body_p("Table 8 lists every variant and Fig. 15 plots validation against test accuracy. On the convolutional variants the differences between validation accuracies are small on BreakHis, and the validation-selected setting is not the one with the highest test accuracy there (frozen DenseNet-121, 89.27%); we keep the pre-registered choice. The t-SNE embedding of the Phikon-v2 features (Fig. 16) shows that benign and malignant images are not cleanly separated in two dimensions, which fits the moderate accuracies on BreakHis.", first=False)
P.mode(1)
P.table_caption("**Table 8.** Feature variants: RFRKM-final accuracy (%) on validation and test data; parenthetic ranks are within the test column (higher is better). † headline fused setting; ‡ Phikon-v2 (non-commercial licence). Gold shading marks the fused setting, pale gold Phikon-v2.")
frows = [['Features', ('BreakHis', 2), ('BI', 2)], ['', 'Validation', 'Test', 'Validation', 'Test']]
for r in TJ[8][2:]: frows.append(r)
ff = {}
for i, r in enumerate(frows):
    if '†' in r[0]: ff[i] = GOLD
    if '‡' in r[0]: ff[i] = PALE
P.table(frows, [4000, 1600, 1600, 1600, 1600], header_rows=2, aligns=['left'] + ['center'] * 4, fills=ff, size=7.5)
P.para('', size=3, after=0, first=0, line=100)
full_fig(16, 5.2, "**Fig. 15.** Validation accuracy against test accuracy for each feature variant in Table 8. Numeric labels follow table row order; the dashed line marks equal validation and test accuracy.")
P.mode(2)
P.body_p('Each point in Fig. 15 is one feature variant. Points below the dashed diagonal have a lower test than validation accuracy, as expected after selection on validation data; on BI the gap is large for several CNN variants, while the Phikon-v2 point (10) lies close to the diagonal, which supports its choice.', first=False)
full_fig(17, 6.9, "**Fig. 16.** t-SNE of Phikon-v2 features (after PCA to 50 dimensions): BreakHis by class and by magnification, and BI by class. Classes are not cleanly separated in two dimensions, which fits the moderate accuracies.")
P.mode(2)
P.body_p('Fig. 16 projects the Phikon-v2 features to two dimensions: the benign and malignant clouds overlap, the magnifications mix, and the BI classes are likewise not separated, so the classifiers must use directions that a two-dimensional map does not show.', first=False)

# ---- 4.8 behaviour on BI: robust protocol, ablation, runtime
P.mode(2)
P.h2('4.7. Behaviour of the RFRKM head on BI: robust protocol, kernel ablation and cost')
P.body_p("The analyses of this section use a more demanding protocol on BI (5×2 repeated cross-validation with fine-tuning repeated inside every fold, frozen features unless stated; Table 9). There RFRKM-final is statistically tied with the SVM with RBF kernel, and RFRKM-scaled or RFRKM-final has the highest mean accuracy with EfficientNet-B0 and DenseNet-121 features, while Ridge is first with ResNet-50. The kernel ablation (Table 10) shows that the sum of the linear and RBF terms is rarely better than the RBF term alone: an RBF-only variant has the highest mean in 7 of the 10 settings. Table 11 gives fit and inference cost.", first=False)
P.mode(1)
P.table_caption("**Table 9.** BI, robust protocol (5×2 repeated cross-validation, frozen features): accuracy (%, mean ± std) and AUC for three backbones. Ranks in parentheses are among the eight models of each backbone column; higher accuracy ranks first. Gold shading marks RFRKM-final, pale gold the other variants.")
r10 = [['Model', ('ResNet-50', 2), ('EfficientNet-B0', 2), ('DenseNet-121', 2)], ['', 'Acc (%)', 'AUC', 'Acc (%)', 'AUC', 'Acc (%)', 'AUC']]
for r in TJ[9][2:]: r10.append(r)
f10 = {}
for i, r in enumerate(r10):
    if r[0].startswith('RFRKM-final'): f10[i] = GOLD
    elif r[0].startswith('RFRKM'): f10[i] = PALE
P.table(r10, [2700, 1700, 800, 1700, 800, 1700, 800], header_rows=2, aligns=['left'] + ['center'] * 6, fills=f10, size=7.5)
P.para('', size=3, after=0, first=0, line=100)
P.table_caption("**Table 10.** Kernel ablation (test accuracy %, mean ± std) on BI; robust protocol (10 folds) and paper-style (5 seeds). Ranks in parentheses are within each setting row; higher accuracy ranks first. “Sum” is the original RFRKM kernel (RBF plus linear), “scaled” multiplies the features by 1/√*d*.")
r11 = [['Setting / protocol / backbone', 'Sum (original)', 'Sum, scaled', 'RBF only', 'RBF only, scaled', 'Linear only']] + TJ[10][1:]
P.table(r11, [2700, 1500, 1500, 1500, 1700, 1540], aligns=['left'] + ['center'] * 5, size=7.5)
P.para('', size=3, after=0, first=0, line=100)
P.mode(1)
P.table_caption("**Table 11.** Fit time (s, median of 7), inference time (ms/image) and numbers kept at inference; ResNet-50 features, 249 training samples, single thread. Ranks are separate within each metric; lower time or storage ranks first. Gold shading marks the RFRKM family.")
r12 = [['Model', 'Fit (s)', 'Infer (ms)', 'Kept numbers']] + TJ[11][1:]
f12 = {i: PALE for i, r in enumerate(r12) if r[0].startswith('RFRKM')}
P.table(r12, [2400, 1500, 1500, 1700], aligns=['left'] + ['center'] * 3, fills=f12, size=7.5)
P.para('', size=3, after=0, first=0, line=100)
P.mode(2)
P.body_p("RFRKM fits in 0.037 s, a little faster than SVM-RBF (0.079 s) and far faster than random forest (43 s), but it stores 510,450 numbers and so needs the training matrix at inference (0.66 ms per image), as the SVMs and KNN do; logistic regression and ridge keep only 2,049 numbers and are the cheapest at inference (Fig. 17).", first=False)
full_fig(18, 6.3, "**Fig. 17.** (a) Fit time against inference time for the models of Table 11 (log scales). (b) Accuracy rank of the RFRKM family across the three backbones of Table 9; lower rank is better.")
P.mode(2)
P.body_p('Fig. 17(a) shows that RFRKM and RFRKM-scaled sit in the cheap middle of the fit-time/inference-time plane, with random forest far slower and logistic regression and ridge the cheapest at inference. Fig. 17(b) follows the three RFRKM variants over the backbones: RFRKM-final is ranked first with EfficientNet-B0 and DenseNet-121 features and third with ResNet-50 features.', first=False)

# ---- 4.9 limitations
P.mode(2)
P.h2('4.8. Discussion and limitations')
P.body_p("Three things can be said with some confidence. On identical patient-wise BreakHis splits, RFRKM on fused convolutional features is about one point more accurate than ResQ-50 and ResNet-50. That edge is not special to RFRKM: ridge regression, RVFL and support vector machines on the same features do as well or better on BreakHis. On BI with Phikon-v2 features RFRKM has the highest mean, but its lead over the RBF-kernel SVM amounts to two images. We therefore do not claim that RFRKM is the best head, and the printed BreakHis values of ResQ are above ours under a different protocol. One technical point is easy to miss. The original RFRKM with an unscaled sum kernel behaves almost like linear kernel ridge regression on high-dimensional standardised features (Section 3.2). The 1/√*d* scaling is our own addition and is chosen on validation data only, so RFRKM-final gets two searches of 60 configurations where each baseline gets one.", first=False)
P.body_p("The study has limits. Both data sets are small, and a BreakHis split has only about 17 test patients. Test images from one patient are correlated, which the statistical tests do not model. BI has no patient identifiers, so leakage between folds cannot be ruled out. The validation sets of two original BreakHis splits held duplicated images. Our ResQ re-runs on BI do not reproduce the published values. Phikon-v2 has a non-commercial licence, and some variants were tried after test results had been seen.", first=True)

# =============================== 5 COMPARISON WITH ResQ ===============================
P.mode(2)
P.h1('5. Comparison with the hybrid quantum network ResQ')
P.h2('5.1. The two methods and the same-split result')
P.body_p("The comparator is the paper by Guha et al. [32], published in Applied Soft Computing 183 (2025) 113631 (doi 10.1016/j.asoc.2025.113631); its code is public at [[https://github.com/DVLP-CMATERJU/ResQ-Hybrid-Classical-Quantum]]. The code of the present study is at [[%s]]. Both use BreakHis [20] and the Bioimaging 2015 challenge set [21], so the two papers can be read side by side." % GH, first=False)
P.body_p(T("ResQ [32] swaps the last layer of a ResNet for a linear–ReLU–linear block that outputs one number. That number is the angle of an R_{y} rotation on a single qubit, and the expectation of Pauli-Z is the class score (Eqs. @resq1@, @resq2@). The whole chain is trained end to end for 500 epochs with SGD on a 16 GB NVIDIA P5000 GPU. Our head works differently. The backbone is fixed, one kernel matrix is built, and a single linear system is solved (Eqs. @kern@–@score@). So the two methods differ in the classifier, but also in what is trained: ResQ trains the backbone, RFRKM does not."), first=False)
P.body_p("The fairest test is the same-split comparison of Section 4.1. There RFRKM-final with fused features is 0.94 points above ResQ-50 and 1.17 points above ResNet-50, and with Phikon-v2 features the gaps grow to 2.02 points (95% CI [1.24, 2.81]) and 2.25 points ([1.49, 3.03]), both with *p*_{H} = 0.001 (Table 7). On the same images, the same patient lists and the same test predictions, the closed-form head is therefore the more accurate one, and the gain does not depend on a quantum layer.")
full_fig(10, 5.4, "**Fig. 18.** ResQ-50 and the RFRKM head side by side. ResQ-50 trains the whole network with back-propagation and the parameter-shift rule through a one-qubit circuit; the RFRKM head is fitted by one linear solve on features.")
P.mode(2)
P.body_p('Fig. 18 makes the cost difference concrete. ResQ-50 trains the whole chain (ResNet-50, fully connected layers, one-qubit circuit) with back-propagation and the parameter-shift rule, whereas the RFRKM head takes fixed features and needs one closed-form solve, with no gradient training of the head.', first=False)
P.mode(2)
P.h2('5.2. Printed results of the ResQ paper')
P.body_p("Table 12 sets the numbers printed in [32] next to ours. The protocols differ, because the ResQ folds and patient lists are not published, so this is context and not a significance test. Table 13 lists the differences. On BI, RFRKM-final with fused features (88.42%) is 1.38 points above the printed ResQ-50 and 5.09 points above the printed ResNet-50, and with Phikon-v2 features (91.23%) it is 4.19 points above ResQ-50 and 2.27 points above ResQ-152 (88.96%), the best BI model of the ResQ paper. On BreakHis at 400× the printed patient-wise ResQ-50 reaches 84.75%, against 89.66% (fused) and 89.12% (Phikon-v2) here.")
def rank_str(vals, i):
    v = vals[i]
    if v is None: return '–'
    better = sum(1 for w in vals if w is not None and w > v + 1e-9)
    return '%.2f (#%d)' % (v, better + 1)
data5 = [
 ('ResQ-50, as printed [32]', [94.98, 93.27, 89.67, 84.75], 87.04),
 ('ResNet-50, as printed [32]', [95.19, 91.99, 91.68, 84.75], 83.33),
 ('ResQ-152, as printed [32]', [None]*4, 88.96),
 ('ResQ-50, our re-run', [86.02, 89.22, 84.89, 87.66], 60.00),
 ('ResNet-50, our re-run', [85.81, 88.68, 83.85, 88.48], 65.26),
 ('RFRKM-final, fused CNN, ours', [87.13, 89.09, 85.34, 89.66], 88.42),
 ('RFRKM-final, Phikon-v2, ours', [90.80, 89.39, 85.47, 89.12], 91.23),
]
cols = [[d[1][k] for d in data5] for k in range(4)]
means = [None if d[1][0] is None else round(sum(d[1]) / 4, 2) for d in data5]
bi = [d[2] for d in data5]
rows5 = [['Model (source)', 'BreakHis 40×', '100×', '200×', '400×', 'Mean', 'BI']]
for i, d in enumerate(data5):
    rows5.append([d[0]] + [rank_str(cols[k], i) for k in range(4)] + [rank_str(means, i), rank_str(bi, i)])
rows5.insert(1, [('Published, patient-wise BreakHis / 5-fold BI (their folds)', 7)])
rows5.insert(5, [('Same-split re-runs and RFRKM (this study; BreakHis duplicates removed)', 7)])
P.mode(1)
P.table_caption("**Table 12.** ResQ numbers printed in [32] against our numbers (mean test accuracy, %). The protocols differ (their folds and patient lists are not published), so this table is context only. Printed BreakHis values are the patient-wise Table 4 of [32] and the mean is over its four magnifications; printed BI values are its 5-fold Table 3 (ResQ-152 is its best BI model; no patient-wise BreakHis value is printed for it). Parenthetic ranks are within each column over the rows that have a value; higher accuracy ranks first. Gold shading marks RFRKM-final.")
P.table(rows5, [3300, 1250, 1250, 1250, 1250, 1250, 890], aligns=['left'] + ['center'] * 6, fills={7: GOLD, 8: GOLD, 1: 'EDEDED', 5: 'EDEDED'}, size=7.5)
P.para('', size=3, after=0, first=0, line=100)

# ---- Table 13
rows13 = [['Setting', 'ResQ-50 (accuracy, %)', 'RFRKM-final, fused', 'RFRKM-final, Phikon-v2', 'Fused − ResQ-50', 'Phikon-v2 − ResQ-50']]
def d(a, c): return '%+.2f' % (c - a)
for lab, rq, fu, ph in [
    ('BreakHis 40× (printed)', 94.98, 87.13, 90.80),
    ('BreakHis 100× (printed)', 93.27, 89.09, 89.39),
    ('BreakHis 200× (printed)', 89.67, 85.34, 85.47),
    ('BreakHis 400× (printed)', 84.75, 89.66, 89.12),
    ('BreakHis, mean of four (printed)', 90.67, 87.81, 88.70),
    ('BI, 5-fold, ResQ-50 (printed)', 87.04, 88.42, 91.23),
    ('BI, 5-fold, ResQ-152 (printed)', 88.96, 88.42, 91.23)]:
    rows13.append([lab, '%.2f' % rq, '%.2f' % fu, '%.2f' % ph, d(rq, fu), d(rq, ph)])
rows13.append(['BreakHis, same splits (re-run)', '86.95', '87.80', '88.70', '+0.94*', '+2.02*'])
P.mode(1)
P.table_caption("**Table 13.** Direct comparison of RFRKM-final with ResQ. Printed rows use the values of [32] (their folds and patient lists are not published, so differences are indicative); the last row uses our own re-run of ResQ-50 on identical splits (paired bootstrap, 20 runs). The ResQ-152 row is compared with the same RFRKM values as the ResQ-50 row. * The 95% interval excludes zero and the Holm-adjusted *p* is below 0.05 (Tables 3 and 7). Positive differences favour RFRKM-final. Gold shading marks the same-split row.")
P.table(rows13, [2900, 1350, 1350, 1450, 1250, 1450], aligns=['left'] + ['center'] * 5, fills={8: GOLD}, size=8)
P.para('', size=3, after=0, first=0, line=100)
P.mode(2)
P.h2('5.3. Where RFRKM does not win, and the cost')
P.body_p("The table also shows where RFRKM does not win. At 40×, 100× and 200× the printed patient-wise ResQ-50 values are higher than ours, by 3.9 to 7.9 points, and the printed mean over the four magnifications (90.67%) is above our 87.81% and 88.70%. We cannot say whether that gap is due to the method or to the protocol, since a duplicated patient, the choice of test patients and the number of seeds all move BreakHis numbers by several points. One more detail is worth noting. In the same patient-wise table ResQ-50 and ResNet-50 average 90.67% and 90.90%, so on those splits the quantum layer does not separate the two networks on average; the advantage that ResQ shows is clearest on its random image-level splits.", first=False)
P.body_p("The two methods also differ in cost (Fig. 18, Table 11). The ResQ paper reports 607 minutes of training for ResQ-50 on BreakHis 400× and 2 s per image on the real quantum processor ibm_brisbane. The RFRKM head is fitted in a median of 0.037 s on 249 training samples of ResNet-50 features, on one CPU thread, and needs 0.66 ms per image at test time. These numbers come from different data sizes and machines, they leave out the one forward pass through the backbone that RFRKM needs for feature extraction, and they should not be read as a speed benchmark. They do show that a closed-form head needs no GPU training and no quantum hardware. ResQ keeps its own advantage in circuit size: one qubit, depth 1 and three gates.")
P.body_p("In short, on the same data and splits RFRKM-final is the more accurate method, it is also higher than the printed ResQ values on BI and at 400× on BreakHis, and it is far cheaper to fit. The printed ResQ values at 40×–200× are higher than ours, and ResQ remains ahead on circuit size. Figure 9 and Table 13 summarise this picture.")


# =============================== 5 CONCLUSION ===============================
P.h1('6. Conclusion and future work')
P.body_p("A closed-form RFRKM head on deep features of breast histology images beats the hybrid ResQ-50 and its ResNet-50 on identical BreakHis splits, by 0.94 and 1.17 points with fused features and by 2.02 and 2.25 points with Phikon-v2 features. It is also above the printed ResQ-50 on BI (88.42% and 91.23% against 87.04%) and above the best printed ResQ model on BI when Phikon-v2 features are used (91.23% against 88.96%), and its fit takes a fraction of a second without a GPU. Against standard classifiers it is competitive but not better: on BreakHis it ranks 6th of 8 with fused features. What matters most is the feature set. Phikon-v2 raised RFRKM on both data sets, to 91.23% on BI and 88.70% on BreakHis. Anyone using BreakHis should treat the two folders of patient 14-13412 as one patient. Next steps are to obtain the ResQ split lists for an exact comparison, to run every classifier on every split, to add an external breast data set, and to ask the RFRKM authors about a pathology encoder with a licence that allows wider use.", first=False)

P.h1('Code and data availability')
P.body_p("Both data sets are public: BreakHis [20] and Bioimaging2015 ([[http://www.bioimaging2015.ineb.up.pt/dataset.html]]), the latter as used in [32]. All code, per-run result files, test scores and the scripts that build the tables and figures of this paper are available at [[%s]]. The RFRKM method is that of [43]; ResQ is that of [32] (code at [[https://github.com/DVLP-CMATERJU/ResQ-Hybrid-Classical-Quantum]])." % GH, first=False)
P.h1('Declaration of competing interest')
P.body_p("The author declares no known competing financial interests or personal relationships that could have influenced the work reported here (to be confirmed by all authors).", first=False)
P.h1('Acknowledgments')
P.body_p("The authors of RFRKM and ResQ are thanked for releasing their code. Funding and further acknowledgements are to be completed by the authors.", first=False)

# =============================== REFERENCES ===============================
P.h1('References')
for i, (auth, title, venue, year, url) in enumerate(REFS, 1):
    p = OxmlElement('w:p'); ppr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '0'); sp.set(qn('w:after'), '20'); sp.set(qn('w:line'), '240'); sp.set(qn('w:lineRule'), 'auto'); ppr.append(sp)
    ind = OxmlElement('w:ind'); ind.set(qn('w:left'), '374'); ind.set(qn('w:hanging'), '374'); ppr.append(ind)
    j = OxmlElement('w:jc'); j.set(qn('w:val'), 'left'); ppr.append(j); p.append(ppr)
    p.append(P._run('[%d]' % i, 8.5)); P.rich(p, '\t%s, “%s,” %s, %d. ' % (auth, title, venue, year), 8.5)
    p.append(P._link(url, url, 8.5))
    P._add(p)
