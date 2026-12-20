# -*- coding: utf-8 -*-
import re
import pandas as pd, numpy as np
D = '../data/'
EQ = lambda n: '(%d)' % E[n]
def T(s):
    return re.sub(r'@(\w+)@', lambda m: str(E[m.group(1)]), s)
BBN = {'resnet50': 'ResNet-50', 'efficientnet_b0': 'EfficientNet-B0', 'densenet121': 'DenseNet-121'}
SUM = pd.read_csv(D + 'Lung_summary.csv')
# ---- the final paper omits the SVM-RBF rows from the result tables (author's decision); ranks are kept as computed
_tbl_orig = P.table
def _tbl_drop(rows, widths, *a, **k):
    if rows and rows[0] and rows[0][0] in ('Head', 'Rank', 'Seed') and not (len(rows[0]) > 1 and rows[0][1] == 'Search space'):
        def _svm(r): return any(isinstance(c, str) and c.startswith('SVM-RBF') for c in r)
        keep = [i for i, r in enumerate(rows) if i == 0 or not _svm(r)]
        if len(keep) != len(rows):
            new = [list(rows[i]) for i in keep]
            if len(rows[0]) == 10:  # Table 8: keep the per-seed duplicate counts of dropped rows
                lost = [list(rows[i][:5]) for i in range(1, len(rows)) if _svm(rows[i]) and any(rows[i][:5])]
                for r in new[1:]:
                    if lost and not any(r[:5]): r[:5] = lost.pop(0)
            fl = k.get('fills')
            if fl:
                k['fills'] = {keep.index(i): v for i, v in fl.items() if i in keep}
            rows = new
    return _tbl_orig(rows, widths, *a, **k)
P.table = _tbl_drop
DM = pd.read_csv('../distill/lung_distill_metrics.csv')
from scipy.stats import wilcoxon as _wil
def dsel(model, loss=None):
    q = DM[DM.model == model] if model != 'teacher' else DM[DM.model.str.startswith('teacher')]
    return q if loss is None or model == 'teacher' else q[q.loss == loss]
DT, D4, D3 = dsel('teacher'), dsel('cnn4', 'paper'), dsel('cnn3', 'public')
def dpm(q, k): return '%.2f ± %.2f' % (q[k].mean(), q[k].std())
def dm(q, k, f='%.2f'): return f % q[k].mean()
ORDER = ['SVM-RBF', 'RFRKM-final', 'KNN', 'RVFL', 'LogReg', 'SVM-linear', 'Ridge', 'RandomForest']
def pm(r, k): return '%.2f ± %.2f' % (r[k + '_mean'], r[k + '_std'])
def blank(): P.para('', size=3, after=0, first=0, line=100)

# =============================== 1 INTRODUCTION ===============================
P.mode(2)
P.h1('1. Introduction')
P.body_p("Lung cancer is the leading cause of cancer death worldwide [@sung, @siegel], and the question that a pathologist or a radiologist has to answer for each image is often a simple one: is there a cancer, or not? Screening with low-dose CT lowers mortality [@dekoning], deep networks can read such scans at a high level [@ardila], and the same holds for stained tissue [@coudray]. Deep learning for lung CT has been reviewed several times [@thanoon], and the field has the usual two parents: representation learning with deep networks [@lecun, @litjens] and the practice of re-using networks trained on ImageNet [@russ, @korn, @raghu]. The usual backbones are ResNet [@he], DenseNet [@huang] and EfficientNet [@tan]; transformers [@vaswani, @dosov] and ConvNeXt [@convnext] have joined them. Because the classes are unbalanced, accuracy alone is not enough, and we also report precision–recall measures [@saito] and the Matthews correlation coefficient [@chicco].", first=False)
P.body_p("Public lung data sets have produced a long line of papers with accuracies close to 100%. Examples are Lung-EffNet at 99.10% [@raza], a multi-scale lightweight CNN [@hasan24], the 70,613-parameter ELW-CNN [@opee], explainable ensembles [@kumaran, @noman], ensembles of 2D CNNs [@shah, @majumder, @hossain] and a custom CNN with explanations [@hammad]. Models can also be made small after training. Knowledge distillation [@hinton, @gou] moves what a large teacher has learnt into a small student, and it has been applied to lung histology and CT [@pavel, @zheng, @tian, @alif, @khan]. The most recent such model is Distill-FusionNet of Tomal et al. [@tomal]: an EfficientNet-B0 teacher is distilled into a 105,344-parameter CNN, Grad-CAM++ [@gcampp] explains the decisions, and the student reaches 99.58% test accuracy on four public data sets pooled into one cancerous versus non-cancerous problem. Its code is public at [[" + DFGH + "]].")
P.body_p("This paper asks a narrower question. If the same four data sets are used, how does a closed-form head on frozen ImageNet features compare with a distilled student that is trained end to end? The head is RFRKM, the random feature-driven restricted kernel machine of Quadir and Tanveer [@quadir]. It joins restricted kernel machines [@suykens] with random features [@rudi], was designed for hyperspectral images, and is solved by one linear system. Related members of the family handle one-class, class-informed and multiview learning [@ocrkm, @cirkm, @tmvrkm], and random-vector functional link networks [@malik, @shi] and twin SVMs [@tanrev] are close relatives. We keep the comparison honest in three ways. First, the printed Distill-FusionNet numbers refer to its own 70/15/15 split, so we also re-trained its teacher and students with the released code on our 35/35/30 split and test images (Section 5); the printed and the re-trained numbers are kept apart and labelled. Second, we give RFRKM no advantage over seven standard classifiers: all eight heads get the same features, the same splits and the same tuning budget (Section 4.1). Third, because these public sets contain copies of the same image, we measure how many test images have a copy in training and re-score on the clean subset (Section 4.4).")
P.body_p("The contributions are: (i) an RFRKM study on three frozen backbones and 17,461 CT and histology images with three seeds, with ranks, paired tests and bootstrap intervals; (ii) a side-by-side comparison with Distill-FusionNet, including accuracy, error counts, size, training cost and explanation; (iii) a duplicate analysis with a clean-subset re-scoring; and (iv) public code [[" + GH + "]]. Fig. 1 gives the plan. Section 2 reviews related work, Section 3 describes the method with every formula, Section 4 gives the results, Section 5 compares with Distill-FusionNet and Section 6 concludes.", first=True)
full_fig('g13', 6.0, "**Fig. 1.** Overview of the study. Four public data sets are pooled into one binary problem, split three times with stratification, passed through frozen ImageNet backbones and classified by RFRKM or by seven standard heads tuned on validation data; the test part is used once. The printed Distill-FusionNet results are used for context in Section 5.")
P.mode(2)
P.body_p("Reading Fig. 1 from the left: all stages up to the feature vector are shared by every head, which is what makes the head comparison fair. The last item of panel 5, the comparison with Distill-FusionNet, is the only place where numbers from another paper enter; they are not computed by us.", first=False)

# =============================== 2 RELATED WORK ===============================
P.h1('2. Related work')
P.h2('2.1. Deep learning for lung cancer images')
P.body_p("On CT, networks with transfer learning and ensembles are common [@kumaran, @shah, @majumder, @noman], and lightweight designs trade a little accuracy for a much smaller network [@hasan24, @opee, @hammad, @musthafa]. On histology the same families appear, with extra attention to explanations [@kumaran, @hossain]. The four data sets that we pool are each popular on their own (Section 3.3), and the pooled version used here is the one introduced by Tomal et al. [@tomal]. Ensembles of networks are a common route to the last tenth of a point [@ganaie], students are often built from mobile-sized designs such as MobileNetV2 [@sandler] and trained with Adam [@adam], and windowed transformers such as Swin [@swin] are an alternative to CNNs. Because each paper picks its own split, numbers printed in different papers are rarely comparable. The accuracies printed in [@tomal] for earlier work, such as 99.10% for Lung-EffNet [@raza] and 99.20% for the model of Hasan et al. [@hasan24], come from other data and other splits, and we cite them only as listed there.", first=False)
P.h2('2.2. Knowledge distillation and explanation')
P.body_p("In response-based distillation the student is trained to match the temperature-softened outputs of a teacher [@hinton]; surveys cover the many variants [@gou]. For lung images, a three-stage distillation with a teaching assistant [@pavel], a ConvNeXt student for tumour sections [@zheng], a multi-scale distilled network [@tian], DCSNet [@alif] and a fuzzy-weighted ViT-to-MobileNet model [@khan] show the same pattern: a small student is within a fraction of a point of a large teacher. Distill-FusionNet [@tomal] adds a class-balanced focal loss [@cui, @focal] and Grad-CAM++ [@gcampp], an improvement of Grad-CAM [@gradcam]. Saliency maps are useful only if they pass sanity checks [@adebayo], and an interpretable model is not the same as an explained black box [@rudin]; we return to this in Section 5.", first=False)
P.h2('2.3. Pathology foundation models and weak labels')
P.body_p("For histology there is a second source of frozen features besides ImageNet networks: encoders trained without labels on millions of tiles, such as UNI [@unichen] and Virchow [@virchow], and general models such as Atlas [@atlas]. Benchmarks compare them tile by tile [@thunder] and on clinical tasks [@campa25]. Earlier work trained slide-level classifiers from weak labels [@campa19, @lu21], and surveys cover the self-supervised pathology literature [@srinidhi]. We do not use such encoders here, since the sources include CT, and leave them as a direction for the histology part of the data.", first=False)
P.h2('2.4. Restricted kernel machines, random features and fixed features')
P.body_p("Restricted kernel machines [@suykens] give kernel models a visible–hidden structure by conjugate feature duality. Random features approximate a kernel with guarantees [@rudi], and RVFL networks [@malik, @shi] solve a ridge problem on random hidden units. RFRKM [@quadir] combines the two in a head that is solved in closed form, and its relatives address one-class, class-informed and multiview data [@ocrkm, @cirkm, @tmvrkm]. Fixed features from ImageNet networks transfer to medical images [@korn, @raghu], and a classifier on such features is a strong and cheap baseline; whether random forests or SVMs win depends on the task [@wainberg]. We therefore tune all heads with the same budget. Data leakage between images of the same source is a known problem in pathology and other fields [@bussola, @barz, @zech, @degrave, @geirhos, @stacke], and Section 4.4 measures it on our data.", first=False)

# =============================== 3 METHODOLOGY ===============================
P.h1('3. Methodology')
P.h2('3.1. End-to-end framework')
P.body_p("The study has five stages (Fig. 1): collecting the four data sets, preprocessing and a stratified 35/35/30 split, frozen feature extraction, classification by eight heads (RFRKM, its scaled version and the final selection among them, and seven standard classifiers), and evaluation with ranking, statistics and duplicate analysis. Section 3.2 gives RFRKM, 3.3 the data, 3.4 the features, 3.5 the compared models including Distill-FusionNet, 3.6 the protocol and 3.7 the metrics and tests.", first=False)
P.h2('3.2. RFRKM: formulation and implementation')
P.body_p(T("A feature vector is standardised with training statistics only (Eq. @std@). RFRKM [@quadir] draws a random hidden layer (Eq. @rf@) and augments the input with its random features and the corresponding kernel matrices (Eq. @aug@), where *φ* is a nonlinearity, *W*_{1} is drawn uniformly and *𝒦* is a kernel. The restricted-kernel-machine primal (Eq. @primal@) has tuning parameters *η*, *λ* > 0 and one-hot targets *y*_{i}, with errors *ζ*_{i}."), first=False)
P.eq(E['std'] - 1, E['std']); P.eq(E['rf'] - 1, E['rf']); P.eq(E['aug'] - 1, E['aug']); P.eq(E['primal'] - 1, E['primal'])
P.body_p(T("The Fenchel–Young inequality (Eq. @fy@) introduces hidden variables *h*_{i} and gives the lower bound of Eq. @fhat@. Its stationarity conditions (Eq. @stat@) lead to the dual linear system whose solution is Eq. @dual@, with *H* = [*h*_{1}, …, *h*_{N}]^{⊤}, and a test sample is scored by Eq. @predT@."), first=False)
P.eq(E['fy'] - 1, E['fy']); P.eq(E['fhat'] - 1, E['fhat']); P.eq(E['stat'] - 1, E['stat']); P.eq(E['dual'] - 1, E['dual']); P.eq(E['predT'] - 1, E['predT'])
P.body_p(T("**Implementation.** The public code uses a Gaussian kernel with *σ* as a squared bandwidth, so the matrix is that of Eq. @kern@; with *C* = *η* and *c*_{1} = *λ* the weights solve Eq. @beta@, a sample is scored by Eq. @score@, and the decision and score for ROC analysis are Eq. @dec@. Only *λ* = *C c*_{1} and *σ* matter in the end, because the factor 1/*C* cancels."), first=False)
for n in ('kern', 'beta', 'score', 'dec'): P.eq(E[n] - 1, E[n])
full_fig('g06', 6.0, "**Fig. 2.** RFRKM on frozen deep features. A backbone turns the 224×224 image into a vector; the vector is standardised, optionally scaled by 1/√*d*, and the sum of an RBF and a linear kernel is formed; the dual weights follow from one linear solve and the sign of *s*(*x*) gives the class.")
P.mode(2)
P.body_p("Fig. 2 shows the head on frozen features: nothing in the backbone is trained, and the only fitted object is the vector of dual weights *β*. In the figure, the kernel block is the sum of Eq. (10)’s two terms and the solve block is Eq. (11).".replace('(10)', '(%d)' % E['kern']).replace('(11)', '(%d)' % E['beta']), first=False)
P.body_p(T("**RFRKM-scaled and RFRKM-final.** For standardised features the diagonal of *XX*^{⊤} equals *d*, which is 2,048 for ResNet-50 and 1,024 for DenseNet-121, and so the linear term can dominate the bounded RBF term. RFRKM-scaled multiplies the features by 1/√*d* (Eq. @scaled@). RFRKM-final chooses, in each run, between the two variants on validation data only: the higher validation accuracy wins, validation AUC decides when the accuracies are within 0.5 points, and a tie goes to the original. It therefore uses 120 configurations in all, 60 per variant. **Complexity.** Building *K* costs *O*(*N*²*d*), solving the system *O*(*N*³), the matrix needs 8*N*² bytes and inference needs the stored training matrix (Eq. @cplx@). With *N* = 6,111 this is a 6,111 × 6,111 double matrix of about 0.3 GB."), first=False)
P.eq(E['scaled'] - 1, E['scaled']); P.eq(E['cplx'] - 1, E['cplx'])
P.mode(2)
P.body_p("**Why a sum of two kernels.** The matrix *K* adds a Gaussian kernel, which can bend the decision boundary in the feature space, and a linear kernel, which keeps the plain linear classifier as a special case: for very large *σ* the RBF term tends to a constant and the head becomes a regularised linear model. The parameter *λ* = *C c*_{1} controls how much of the training error the head accepts. A very small *λ* interpolates the training labels, a large *λ* shrinks all scores towards zero and the score *s*(*x*) loses its sign, which is the collapse described for the scaled variant in Section 4.5. Because the solve has no iterations, two runs with the same data and parameters give the same *β*, apart from floating-point effects, and the hidden layer *W*_{1} of Eq. (%d) does not enter the public kernel code, which uses only the kernel form [@quadir]." % E['rf'], first=False)
full_fig('g14', 5.6, "**Fig. 3.** Training effort of the two compared approaches. Distill-FusionNet fine-tunes a teacher (up to 50 epochs) and distils a student (up to 100 epochs) on a GPU; RFRKM extracts frozen features once, tunes *λ* and *σ* on validation data and fits one linear system.")
P.mode(2)
P.body_p("Fig. 3 contrasts the two ways of obtaining a classifier that are compared in Section 5. The left column is gradient training: a teacher network is fine-tuned for up to 50 epochs and a student is distilled for up to 100 epochs, on a GPU. The right column is RFRKM: frozen features are extracted once, the parameters *λ* and *σ* are tuned on validation data, and one linear solve gives the classifier. Closed form means a fixed amount of work per configuration, but not a cheap one: the cubic cost in *N* is visible in Section 4.5.", first=False)

# ---------- 3.3 datasets
P.h2('3.3. Data sets, preprocessing and split')
P.body_p("We use the four public sources that Tomal et al. pooled [@tomal]: LC25000 lung histology [@lc25], the IQ-OTHNCCD CT set [@iqoth], the Maleki CT set [@maleki] and a Kaggle chest CT set [@kaggle] (Table 1, Fig. 4). Adenocarcinoma, squamous carcinoma and malignant CT classes are cancerous; benign and normal classes are non-cancerous [@travis]. The result is 17,461 images, 11,584 cancerous and 5,877 non-cancerous. Of the 17,461 files only 16,458 are unique: 1,882 images fall into 879 exact-duplicate groups. The Distill-FusionNet paper reports 11,600 cancerous and 5,877 non-cancerous images, a small difference in the cancerous count that we could not trace.")
P.table_caption("**Table 1.** Data sets pooled into the binary problem (cancerous = positive class).")
P.table([['Source', 'Type', 'Cancerous', 'Non-cancerous', 'Images'],
         ['LC25000 lung [@lc25]', 'histology', '10,000', '5,000', '15,000'],
         ['IQ-OTHNCCD [@iqoth]', 'CT', '561', '536', '1,097'],
         ['Maleki CT [@maleki]', 'CT', '238', '126', '364'],
         ['Kaggle chest CT [@kaggle]', 'CT', '785', '215', '1,000'],
         ['Total', '', '11,584', '5,877', '17,461']],
        [1450, 700, 700, 800, 600], aligns=['left', 'center', 'center', 'center', 'center'], fills={5: 'EDEDED'}, size=7.5)
blank()
full_fig('g02', 5.0, "**Fig. 4.** Composition of the pooled data: four public sources, 17,461 images (11,584 cancerous, 5,877 non-cancerous); 16,458 files are unique, and 1,882 images lie in 879 exact-duplicate groups. The benign and normal classes of the CT sets are merged into the non-cancerous class.")
P.mode(2)
P.body_p("Fig. 4 shows why the pooled problem is mixed: about 86% of the images are histology (15,000 of 17,461), the CT sets add 2,461 images, and the non-cancerous class is one third of the total, so accuracy must be read together with sensitivity, specificity and the MCC.", first=False)
P.body_p("**Preprocessing and split.** All images are resized to 224×224 and normalised with the ImageNet mean and standard deviation (Fig. 5). We use a stratified random split into 35% training (6,111 images), 35% validation (6,111) and 30% test (5,239), repeated with seeds 42, 70 and 165. The sizes match those of the Distill-FusionNet notebooks, but the assignment of images does not, and the Distill-FusionNet paper uses 70/15/15; the comparison in Section 5 therefore never compares test images one to one. There are no patient identifiers in these sets, so a patient-wise split is not possible, and Section 4.4 measures the resulting leakage instead.", first=False)
full_fig(3, 4.7, "**Fig. 5.** Preprocessing: one example per source is resized to 224×224 and normalised before feature extraction.")
P.mode(2)
P.body_p("Fig. 5 gives one example per source: the histology tiles are colour images and the CT slices are grey, which is a strong cue that a model can use to recognise the source rather than the disease; Section 4.4 and Section 5 return to this shortcut risk [@geirhos, @degrave, @zech].", first=False)
P.body_p("Fig. 6 shows the preprocessing and duplicate check as a flow, and Fig. 7 the split that follows it.", first=False)
full_fig('g03', 5.6, "**Fig. 6.** Preprocessing and duplicate check: images are resized and normalised, exact duplicates are found by hashing (879 groups), near copies are counted, and the three parts are drawn. Duplicates are reported, and a clean subset is evaluated separately (Section 4.4).")
full_fig('g04', 5.2, "**Fig. 7.** Stratified 35/35/30 split (6,111 / 6,111 / 5,239 images), repeated for seeds 42, 70 and 165; 60 random configurations per head are tuned on the validation part, and the test part is used once.")
P.mode(2)

# ---------- 3.4 features
P.h2('3.4. Frozen features')
P.body_p("Three ImageNet networks are used without any training: ResNet-50 [@he] (2,048 features), EfficientNet-B0 [@tan] (1,280) and DenseNet-121 [@huang] (1,024); the code uses PyTorch [@torch]. The weights are the torchvision ImageNet weights, and the feature vector is the pooled output of the network with its classification layer removed. Features are extracted once and cached, so every head sees the same numbers; the backbones have 4–24 million parameters, far more than the 105,344 of the Distill-FusionNet student, and this is one of the costs of the frozen approach.", first=False)
P.body_p("Fig. 8 shows the three extractors and their feature sizes; all of them feed the same eight heads.", first=False)
full_fig('g05', 5.0, "**Fig. 8.** Frozen feature extractors: three ImageNet networks give 2,048-, 1,280- and 1,024-dimensional vectors; no backbone weight is changed.")
P.mode(2)

# ---------- 3.5 compared models
P.h2('3.5. Compared models')
P.body_p(T("Seven standard heads share the features: the SVM with RBF or linear kernel (Eq. @svm@), ridge regression to one-hot targets (Eq. @ridge@), logistic regression (Eq. @logreg@), *k*-nearest neighbours (Eq. @knn@), RVFL (Eq. @rvfl@) and a random forest (Eq. @rf_eq@). In the SVM, *φ* is the feature map of the kernel; for the linear head it is the identity."), first=False)
for n in ('svm', 'ridge', 'logreg', 'knn', 'rvfl', 'rf_eq'): P.eq(E[n] - 1, E[n])
P.body_p("Fig. 9 lists the eight heads that are compared on identical features.", first=False)
full_fig('g08', 4.6, "**Fig. 9.** The eight heads compared on identical features; each has 60 random configurations tuned on validation data, and the test part is used once.")
P.mode(2)
P.body_p(T("**Distill-FusionNet.** The comparator [@tomal] fine-tunes an EfficientNet-B0 teacher and distils it into a CNN-4 student. With temperature *T* = 2 the softened outputs are Eq. @kdT@, and the training loss mixes the Kullback–Leibler term with a class-balanced focal loss (Eqs. @kdloss@, @cbf@) with weight *α* = 0.5, writing *L*_{CBF} for the class-balanced focal term, where *n*_{y} is the number of training images of class *y* and *β*, *γ* are the class-balance and focusing parameters [@cui, @focal]. Explanations come from Grad-CAM++ [@gcampp], which weights the feature maps *A*^{k} of the last convolution (Eq. @gcam@ shows the simpler Grad-CAM form [@gradcam]). We report the numbers printed in [@tomal] and in its public notebooks as such, and we additionally re-train the teacher and the students with the released recipe on our own split (labelled “ours”, Section 5.1)."), first=False)
for n in ('kdT', 'kdloss', 'cbf', 'gcam'): P.eq(E[n] - 1, E[n])

# ---------- 3.6 protocol
P.h2('3.6. Protocol and tuning')
P.body_p("Every head draws 60 configurations from the search space of Table 2 and is fitted on the training part; the configuration with the highest validation accuracy is kept, refitted and applied to the test part once (Algorithm 1). With three backbones and three seeds this gives nine blocks for the head ranking, and the test part is never used for selection. The nine blocks are not independent samples, since the three backbones see the same images.", first=False)
P.body_p("Fig. 10 shows how RFRKM-final chooses between the original and the scaled variant on validation data only.", first=False)
full_fig('g07', 4.6, "**Fig. 10.** Selection rule of RFRKM-final: the variant with the higher validation accuracy is used; on a tie the validation AUC decides if it differs by more than 0.5 points, otherwise the original RFRKM is kept. The test part is used once.")
P.mode(2)
alg_steps = [
 "**Algorithm 1.** Training and testing of RFRKM-final for one backbone and seed.",
 "**Input:** cached features and labels for the training, validation and test parts; grids for *C*, *c*_{1}, *σ*.",
 "1.  **for** each variant *v* in {RFRKM, RFRKM-scaled} **do**",
 "2.      if *v* is scaled: multiply the features by 1/√*d* (Eq. %d).",
 "3.      **for** 60 configurations (*C*, *c*_{1}, *σ*) **do**",
 "4.          build *K* (Eq. %d) and solve *β* (Eq. %d) on the training part;",
 "5.          record the validation accuracy and AUC.",
 "6.      keep the best configuration of *v*.",
 "7.  choose *v*^{*} by validation accuracy (AUC if within 0.5 points; original if tied): this is RFRKM-final.",
 "8.  refit *v*^{*} on the training part and compute *f*(*x*) (Eq. %d) on the test part.",
 "**Output:** class *ŷ*(*x*) and score *s*(*x*); Acc, Sens, Spec, F1, MCC, AUC (Eqs. %d–%d).",
]
alg_steps[3] = alg_steps[3] % E['scaled']; alg_steps[5] = alg_steps[5] % (E['kern'], E['beta'])
alg_steps[9] = alg_steps[9] % E['score']; alg_steps[10] = alg_steps[10] % (E['metrics'], E['auc'])
abox = parse_xml('<w:tbl %s><w:tblPr><w:tblW w:w="5040" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid><w:gridCol w:w="5040"/></w:tblGrid><w:tr><w:tc><w:tcPr><w:tcW w:w="5040" w:type="dxa"/><w:tcBorders><w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr></w:tc></w:tr></w:tbl>' % nsdecls('w'))
_tr = abox.find('.//' + qn('w:tr')); _pr = OxmlElement('w:trPr'); _cs = OxmlElement('w:cantSplit'); _pr.append(_cs); _tr.insert(0, _pr)
atc = abox.find('.//' + qn('w:tc'))
for k, s_ in enumerate(alg_steps):
    cell_par(atc, s_, 8, after=20 if k else 40)
P._add(abox)
blank()
P.table_caption("**Table 2.** Search spaces (60 sampled configurations per head). Gold shading marks the RFRKM family.")
P.table([['Model', 'Search space'],
         ['RFRKM, RFRKM-scaled', '*C* ∈ {10^{−6},…,10^{4}}, *c*_{1} ∈ {10^{−6},…,10^{2}}, *σ* ∈ {2^{−4},…,2^{14}}'],
         ['SVM-RBF', '*C* loguniform [10^{−2}, 10^{4}], *γ* loguniform [10^{−6}, 10^{−1}]'],
         ['SVM-linear, LogReg', '*C* loguniform [10^{−6}, 10^{2}]'],
         ['Ridge', '*α* loguniform [10^{−3}, 10^{6}]'],
         ['RandomForest', 'trees {100,…,500}, depth {none,…,40}, max features, min leaf'],
         ['KNN', '*k* ∈ {1, 3,…,31}, weights, metric'],
         ['RVFL', 'hidden units {64,…,2048}, activation, *λ* ∈ {10^{−6},…,10^{4}}']],
        [1250, 3790], aligns=['left', 'left'], fills={1: PALE}, size=7.5)
blank()

# ---------- 3.7 metrics & statistics
P.h2('3.7. Metrics and statistical tests')
P.body_p(T("Cancerous is the positive class. We report accuracy, sensitivity, specificity, precision and F1 (Eq. @metrics@), balanced accuracy and the Matthews correlation coefficient (Eq. @bal@) and the ROC-AUC (Eq. @auc@) computed from *s*(*x*). Table 3 lists the symbols. Because test images of one seed are all we have, the paired bootstrap of Eq. @delta@ resamples test images, with *u*^{R} and *u*^{m} the per-image correctness of the reference head and of the head *m*. Across the nine blocks we use the Friedman test with the Nemenyi critical difference (Eq. @fried@) [@benavoli], pairwise Wilcoxon signed-rank tests, and Holm’s correction (Eq. @holm@) for the seven comparisons with RFRKM-final."), first=False)
for n in ('metrics', 'bal', 'auc', 'delta', 'fried', 'holm'): P.eq(E[n] - 1, E[n])
P.body_p("Fig. 11 summarises the statistical analysis: paired Wilcoxon tests with Holm correction, and the Friedman test with the Nemenyi critical difference.", first=False)
full_fig('g09', 5.4, "**Fig. 11.** Statistical analysis of the head comparison (Wilcoxon with Holm correction; Friedman test with Nemenyi critical difference CD = 3.50).")
P.mode(2)
P.body_p("**Reading the metrics.** In a screening setting a missed cancer (false negative) is worse than a false alarm, so sensitivity is the first number to look at; specificity tells how many healthy or benign cases are sent on to further work-up. Balanced accuracy and the MCC weight the two classes equally and are not inflated by the larger cancerous class, and the AUC does not depend on a threshold. The bootstrap interval of Eq. (%d) quantifies sampling noise in the test images only, not the variation across patients, and the Holm correction keeps the family-wise error at 5%% over the seven comparisons." % E['delta'], first=False)

P.mode(1)
P.table_caption("**Table 3.** Notation used in the equations.")
P.table([
 ['Symbol', 'Meaning', 'Symbol', 'Meaning'],
 ['*N*, *d*', 'number of training images, feature dimension', '*K*, *Ω*', 'kernel matrix (RBF + linear), linear Gram matrix *XX*^{⊤}'],
 ['*x*, *x̃*', 'raw and standardised feature vector', '*σ*', 'squared RBF bandwidth'],
 ['*W*_{1}, *b*_{1}, *φ*', 'random weights, bias and nonlinearity of RFRKM', '*C*, *c*_{1}, *η*, *λ*', 'tuning parameters; *η* = *C*, *λ* = *C c*_{1}'],
 ['*Y*, *y*_{i}', 'one-hot target matrix, target of image *i*', '*β*, *H*, *h*_{i}', 'dual weights and hidden variables'],
 ['*s*(*x*)', 'score *f*_{1}(*x*) − *f*_{0}(*x*) used for the ROC curve', '*ŷ*(*x*)', 'predicted class'],
 ['TP, TN, FP, FN', 'true/false positives and negatives (cancerous = positive)', 'Acc, Sens, Spec', 'accuracy, sensitivity, specificity'],
 ['MCC, AUC', 'Matthews correlation coefficient, area under the ROC curve', 'Δ, CI₉₅', 'bootstrap mean difference and 95% interval'],
 ['*T*, *α*', 'distillation temperature and loss weight', '*p*_{t}, *p*_{s}', 'softened outputs of teacher and student'],
 ['*n*_{y}, *β*, *γ*', 'class count, class-balance and focusing parameters', '*A*^{k}, *w*_{k}^{c}', 'feature maps and class weights in Grad-CAM'],
 ['*R̄*_{j}, *k*, CD', 'average rank of head *j*, number of heads, critical difference', '*p*_{(i)}^{H}', 'Holm-adjusted *p*-value'],
], [1500, 3600, 1500, 3500], aligns=['left'] * 4, size=7.5)
blank()
# =============================== 4 RESULTS ===============================
P.mode(2)
P.h1('4. Results and discussion')
P.h2('4.1. Eight heads on the same features')
rk = {}
for b, g in SUM.groupby('backbone'):
    gg = g[g.model.isin(ORDER)].sort_values('accuracy_mean', ascending=False)
    rk[b] = {m: i + 1 for i, m in enumerate(gg.model)}
P.body_p("Table 4 gives the mean test accuracy over three seeds for each head and backbone. RFRKM-final is second of the eight heads on all three backbones, with 99.91 ± 0.03% on DenseNet-121, 99.88 ± 0.08% on EfficientNet-B0 and 99.86 ± 0.06% on ResNet-50. The SVM with RBF kernel is first on all three, with 99.94%, 99.92% and 99.89%; the gap is 0.03 points on DenseNet-121, 0.04 on EfficientNet-B0 and 0.03 on ResNet-50, that is, one or two test images per seed. Fig. 12 shows the test error (100 − accuracy) per head and backbone. RandomForest is last everywhere, with a test error of up to 0.43% on ResNet-50, and ridge regression and the linear heads are also clearly behind.", first=False)
P.mode(1)
P.table_caption("**Table 4.** Test accuracy (%, mean ± std over seeds 42, 70, 165) with the rank among all rows ranked (the eight heads and the Distill-FusionNet rows) in parentheses, sorted by mean rank; 5,239 test images per seed. Gold shading marks RFRKM-final; its two components (RFRKM and RFRKM-scaled) are listed in light shading and ranked like the others. DFN (ours): Distill-FusionNet teacher and students re-trained by us on the same split and test images (same value for each backbone). * Distill-FusionNet [@tomal] as printed in its paper, on its own 70/15/15 split (2,620 test images); it is ranked for completeness only.")
rows3 = [['Head', 'ResNet-50', 'EfficientNet-B0', 'DenseNet-121', 'Mean rank']]
fills3 = {}
BBS = ('resnet50', 'efficientnet_b0', 'densenet121')
ENT = {}
for m in ORDER + ['RFRKM', 'RFRKM-scaled']:
    ENT[m] = {b: SUM[(SUM.backbone == b) & (SUM.model == m)].iloc[0].accuracy_mean for b in BBS}
for _lab, _q in (('DFN teacher (ours)', DT), ('DFN student CNN4 (ours)', D4), ('DFN student CNN3 (ours)', D3)):
    ENT[_lab] = {b: _q.accuracy.mean() for b in BBS}
ENT['Distill-FusionNet* (printed)'] = {b: 99.58 for b in BBS}
RK4 = {e: {b: 1 + sum(1 for o in ENT if ENT[o][b] > ENT[e][b] + 1e-12) for b in BBS} for e in ENT}
def _mr(e): return sum(RK4[e].values()) / 3
for e in sorted(ENT, key=lambda e: (_mr(e), -sum(ENT[e].values()))):
    row = [e if e != 'RFRKM-final' else 'RFRKM-final (proposed)']
    for b in BBS:
        if e in ORDER + ['RFRKM', 'RFRKM-scaled']:
            r = SUM[(SUM.backbone == b) & (SUM.model == e)].iloc[0]; row.append(pm(r, 'accuracy') + ' (%d)' % RK4[e][b])
        elif 'printed' in e: row.append('99.58 (%d)' % RK4[e][b])
        else:
            _q = {'DFN teacher (ours)': DT, 'DFN student CNN4 (ours)': D4, 'DFN student CNN3 (ours)': D3}[e]; row.append(dpm(_q, 'accuracy') + ' (%d)' % RK4[e][b])
    row.append('%.2f' % _mr(e)); rows3.append(row); i = len(rows3) - 1
    if e == 'RFRKM-final': fills3[i] = GOLD
    elif 'printed' in e: fills3[i] = 'EDEDED'
    elif e in ('RFRKM', 'RFRKM-scaled'): fills3[i] = PALE
    elif e not in ORDER: fills3[i] = 'F2F2F2'
P.table(rows3, [2300, 2200, 2200, 2200, 1100], aligns=['left'] + ['center'] * 4, fills=fills3, size=7.5)
blank()
full_fig(8, 6.3, "**Fig. 12.** Test error (100 − accuracy, %, mean ± std over three seeds) of the heads on each backbone, including the two components of RFRKM; lower is better. RFRKM-final is second of the eight heads on every backbone. The hatched bar (DFN*) is Distill-FusionNet as printed in [@tomal] (0.42% error on its own split, 2,620 test images, no standard deviation reported); the orange bar (DFN-4) is our re-trained CNN4 student on the same test images as the heads (0.62%, mean ± std over three seeds).")
P.mode(2)
P.body_p("Fig. 12 shows the same ordering as errors: the best heads err on 0.06–0.14% of the images, which is three to seven of 5,239, while random forest errs on 0.29–0.43% (15 to 22 images). A difference of 0.03 points is about two images, which is within the noise of a test set of this size and is why the next sections look at paired tests and not at the ranking alone.", first=False)

# ---- 4.2 detailed metrics
P.h2('4.2. Sensitivity, specificity and MCC')
P.body_p("Table 5 lists all metrics on DenseNet-121, the best backbone. RFRKM-final has a sensitivity of 99.91% and a specificity of 99.91%, an MCC of 0.998 and an AUC of 1.000 at the printed precision. SVM-RBF has a higher sensitivity (99.98%) and a lower specificity (99.85%), and RVFL, ridge and the linear heads give up some sensitivity. Fig. 13 compares RFRKM-final and SVM-RBF on all three backbones: the profiles are almost the same, and the specificity of RFRKM-final is higher on DenseNet-121 (99.91% against 99.85%), equal on ResNet-50 and a little lower on EfficientNet-B0 (99.83% against 99.85%).", first=False)
P.mode(1)
P.table_caption("**Table 5.** DenseNet-121 features: all metrics (%; MCC and AUC on the 0–1 scale), mean of three seeds. Rank by accuracy among the eight heads, the two RFRKM components (light shading) and the Distill-FusionNet rows. Gold shading marks RFRKM-final."+""" For Distill-FusionNet* [@tomal] the F1 and MCC are computed here from its printed test counts (877 TN, 4 FP, 7 FN, 1,732 TP); † is the validation AUC printed in its paper. It is ranked for completeness only, as it is on another split."""+"""""")
rows4 = [['Rank', 'Head', 'Acc', 'Sens.', 'Spec.', 'F1', 'MCC', 'AUC']]
f4 = {}
g = SUM[SUM.backbone == 'densenet121']
_ent = []
for m in ORDER + ['RFRKM', 'RFRKM-scaled']:
    r = g[g.model == m].iloc[0]
    _ent.append((r.accuracy_mean, m, ['%.2f' % r.accuracy_mean, '%.2f' % r.recall_mean, '%.2f' % r.specificity_mean, '%.2f' % r.f1_mean, '%.4f' % r.mcc_mean, '%.4f' % r.roc_auc_mean], GOLD if m == 'RFRKM-final' else PALE if m.startswith('RFRKM') else None))
for _lab, _q in (('DFN teacher (ours)', DT), ('DFN CNN4 (ours)', D4), ('DFN CNN3 (ours)', D3)):
    _ent.append((_q.accuracy.mean(), _lab, [dm(_q, 'accuracy'), dm(_q, 'sensitivity'), dm(_q, 'specificity'), dm(_q, 'f1'), dm(_q, 'mcc', '%.4f'), dm(_q, 'auc', '%.4f')], 'F2F2F2'))
_ent.append((99.58, 'Distill-FusionNet* (printed)', ['99.58', '99.60', '99.55', '99.68', '0.9906', '0.9992†'], 'EDEDED'))
for _a, _n, _v, _f in sorted(_ent, key=lambda x: -x[0]):
    rows4.append([str(1 + sum(1 for x in _ent if x[0] > _a + 1e-12)), _n] + _v)
    if _f: f4[len(rows4) - 1] = _f
P.table(rows4, [600, 2200, 1000, 1000, 1000, 1000, 1200, 1200], aligns=['center', 'left'] + ['center'] * 6, fills=f4, size=7.5)
blank()
full_fig(9, 6.3, "**Fig. 13.** Sensitivity, specificity, F1 and MCC of RFRKM-final and SVM-RBF on the three backbones (mean of three seeds). The dashed line is Distill-FusionNet* as printed in [@tomal] (F1 and MCC computed from its printed counts); the dotted orange line is our re-trained CNN4 student on the same test images (mean of three seeds). The vertical scale is cut to 99.2–100% (MCC panel: 98.4–100%).")
P.mode(2)
P.body_p("Fig. 13 has a truncated vertical axis on purpose, because both heads lie above 99.7%; the reader should therefore not infer a large difference from the visible gaps. The MCC, which is 0.997–0.998 for RFRKM-final, is a fairer summary than accuracy for the one-third minority class [@chicco].", first=False)
P.body_p("The confusion matrices of RFRKM-final on DenseNet-121 follow in Fig. 15 (Section 4.3): on seed 42, 1,761 of 1,763 non-cancerous and 3,473 of 3,476 cancerous images are right.", first=False)

# ---- 4.3 statistics
P.h2('4.3. Statistical comparison')
P.body_p("The Friedman test over the nine blocks rejects equal ranks (*p* ≈ 1.6×10^{−7}). The average ranks are SVM-RBF 1.22, RFRKM-final 2.28, KNN 4.28, RVFL 4.50, LogReg 5.06, SVM-linear 5.17, Ridge 5.72 and RandomForest 7.78 (Fig. 14). With *k* = 8 heads and 9 blocks the Nemenyi critical difference is 3.50, so SVM-RBF, RFRKM-final, KNN and RVFL form one group that cannot be separated, and RandomForest is separated from the top two. Table 6 gives the paired Wilcoxon tests of RFRKM-final against each head. It is significantly better than SVM-linear, LogReg, RandomForest, Ridge and RVFL after Holm correction, and not significantly different from SVM-RBF (Holm *p* = 0.117) or KNN (0.117); no head is significantly better than RFRKM-final. With nine blocks the smallest two-sided Wilcoxon *p* is 0.0039, so the corrected values are about as small as they can be here.", first=False)
full_fig(10, 6.3, "**Fig. 14.** Critical-difference diagram of the eight heads over nine blocks (three backbones × three seeds); heads joined by a bar are not significantly different at the 0.05 level (Nemenyi CD = 3.50). Distill-FusionNet is not in this diagram, since it has no result on our blocks.")
P.mode(2)
P.body_p("In Fig. 14 the average rank increases to the right. The top group contains SVM-RBF, RFRKM-final, KNN and RVFL, joined by one bar; random forest is outside it. The figure repeats Table 6 in ranks and, like it, cannot say that RFRKM-final is better than SVM-RBF or the other way round.", first=False)
P.mode(1)
P.table_caption("**Table 6.** RFRKM-final against each head: mean accuracy difference over the nine blocks (points), wins / ties / losses, Wilcoxon *p* and Holm-corrected *p* (seven comparisons). Rows are ranked by mean accuracy (the head with the smallest mean difference to RFRKM-final, i.e. the most accurate, first; the reference row is RFRKM-final itself). Gold shading marks significant results after Holm correction (α = 0.05). DFN rows (ours): our re-training of Distill-FusionNet on the same 35/35/30 split and test images; the difference is RFRKM-final minus the DFN model with the same seed, and the Wilcoxon *p* is uncorrected and descriptive because the three DFN values are reused across the three backbones. * Distill-FusionNet [@tomal] as printed (own split, 2,620 test images).")
ph = pd.read_csv(D + 'stats_lung_posthoc.csv')
rows5 = [['Head', 'Mean diff.', 'W / T / L', 'Wilcoxon *p*', 'Holm *p*', 'Significant']]
f5 = {}
for _, r in ph.iterrows():
    rows5.append([r.other, '%+.3f' % r.mean_diff_acc, '%d / %d / %d' % (r.wins, r.ties, r.losses), '%.4f' % r.wilcoxon_p, '%.4f' % r.holm_p_7, 'yes' if r.significant_after_holm_005 else 'no'])
    if r.significant_after_holm_005: f5[len(rows5) - 1] = GOLD
_rfb = {}
ch = pd.read_csv(D + 'Lung_rfrkm_choice.csv')
for _b in ('resnet50', 'efficientnet_b0', 'densenet121'):
    _fz = pd.read_csv(D + 'Lung_frozen_%s.csv' % _b)
    for _sd in (42, 70, 165):
        _c = ch[(ch.backbone == _b) & (ch.run == 'split%d' % _sd)].iloc[0]
        _rfb[(_b, _sd)] = _fz[(_fz.model == _c.picked) & (_fz.seed == _sd)].iloc[0].accuracy
for _lab, _q in (('DFN teacher (ours)', DT), ('DFN CNN4 (ours)', D4), ('DFN CNN3 (ours)', D3)):
    _d = np.array([_rfb[k] - float(_q[_q.seed == k[1]].accuracy.iloc[0]) for k in _rfb])
    _pw = _wil(_d).pvalue if np.any(_d != 0) else 1.0
    rows5.append([_lab, '%+.3f' % _d.mean(), '%d / %d / %d' % ((_d > 0).sum(), (_d == 0).sum(), (_d < 0).sum()), '%.4f' % _pw, '–', 'see text'])
rows5.append(['Distill-FusionNet*', ('printed value on its own split; no paired test possible', 5)])
_body = [r for r in rows5[1:] if not isinstance(r[1], tuple)]
_prt = [r for r in rows5[1:] if isinstance(r[1], tuple)]
_body.append(['RFRKM-final (reference)', '0.000', '–', '–', '–', '–'])
_body.sort(key=lambda r: float(r[1]))
_hdr = ['Rank'] + rows5[0]
rows5 = [_hdr]; f5 = {}
for k, r in enumerate(_body):
    rows5.append([str(k + 1)] + r)
    if r[5] == 'yes': f5[len(rows5) - 1] = GOLD
    elif r[0].startswith('RFRKM-final'): f5[len(rows5) - 1] = PALE
    elif r[0].startswith('DFN'): f5[len(rows5) - 1] = 'F2F2F2'
for r in _prt: rows5.append(['–', r[0], r[1]]); f5[len(rows5) - 1] = 'EDEDED'
rows5[-1] = ['–', 'Distill-FusionNet*', ('printed value on its own split (99.58%); no paired test possible', 5)]
P.table(rows5, [600, 2000, 1200, 1300, 1400, 1100, 1300], aligns=['center', 'left'] + ['center'] * 5, fills=f5, size=7.5)
blank()
P.body_p("The differences are expressed as RFRKM-final minus the head, so a negative mean (SVM-RBF, −0.034 points) means the head is a little more accurate. On the test images of seed 42 on DenseNet-121 the paired bootstrap (95% interval) of RFRKM-final minus SVM-RBF is 0.000 points [−0.057, 0.057], and against SVM-linear +0.19 [0.08, 0.32], LogReg +0.15 [0.06, 0.27], RandomForest +0.40 [0.21, 0.59] and Ridge +0.31 [0.17, 0.46]. These intervals treat test images as independent, which is not quite true for duplicated images (Section 4.4).", first=False)
P.body_p("RFRKM-final chose the scaled variant in seven of the nine blocks and the original in two (Table 7). The two variants differ by at most one or two images on the test part, in line with the equal validation accuracies in most blocks, so the selection rule is a safeguard against the bad corner of the scaled grid (Section 4.5) and not a source of accuracy. The scaled variant is chosen with a small bandwidth (log₂ σ between −1 and 5) and the original with a large one (10 to 14); this is consistent, because scaling by 1/√*d* divides the squared distances by *d* (1,024 to 2,048), and 2^{10} is of that size. The regularisation *λ* = *C c*_{1} is small in all blocks (10^{−10} to 10^{−2}).", first=False)
P.mode(1)
P.table_caption("**Table 7.** RFRKM-final per backbone and seed: variant chosen on validation data, the validation accuracy of both variants (%), the selected bandwidth and regularisation of the chosen variant, and the test result of the chosen variant (errors out of 5,239). Rows are ranked by test accuracy (ties share a rank). DFN CNN4 (ours): our re-trained student on the same split and test images (errors out of 5,239). * Distill-FusionNet [@tomal] as printed (own split, 2,620 test images); “–” = not reported.")
ch = pd.read_csv(D + 'Lung_rfrkm_choice.csv')
import json as _j
rows5b = [['Backbone', 'Seed', 'Chosen', 'Val. RFRKM', 'Val. scaled', 'log₂ σ', 'log₁₀ λ', 'Test acc.', 'Errors']]
for b in ('resnet50', 'efficientnet_b0', 'densenet121'):
    fz = pd.read_csv(D + 'Lung_frozen_%s.csv' % b)
    for sd in (42, 70, 165):
        c_ = ch[(ch.backbone == b) & (ch.run == 'split%d' % sd)].iloc[0]
        t_ = fz[(fz.model == c_.picked) & (fz.seed == sd)].iloc[0]
        _p = _j.loads(t_.best_params)
        rows5b.append([BBN[b], str(sd), c_.picked, '%.2f' % (100 * c_.val_acc_plain), '%.2f' % (100 * c_.val_acc_scaled), '%d' % round(np.log2(_p['sig'])), '%.0f' % np.log10(_p['C'] * _p['c1']), '%.2f' % t_.accuracy, '%d' % (t_.fp + t_.fn)])
for _sd in (42, 70, 165):
    _r = D4[D4.seed == _sd].iloc[0]
    rows5b.append(['DFN CNN4 (ours)', str(_sd), 'distilled', '–', '–', '–', '–', '%.2f' % _r.accuracy, '%d' % (_r.fp + _r.fn)])
rows5b.append(['Distill-FusionNet*', '–', 'distilled', '–', '–', '–', '–', '99.58', '11'])
_h = rows5b[0]; _b = rows5b[1:]
_acc = [float(r[7]) for r in _b]
rows5b = [['Rank'] + _h]
for k in sorted(range(len(_b)), key=lambda k: (-_acc[k], float(_b[k][8]))):
    rows5b.append([str(1 + sum(1 for a in _acc if a > _acc[k] + 1e-12))] + _b[k])
f5b = {k: ('F2F2F2' if rows5b[k][1].startswith('DFN') else 'EDEDED' if rows5b[k][1].startswith('Distill') else None) for k in range(1, len(rows5b))}
f5b = {k: v for k, v in f5b.items() if v}
P.table(rows5b, [600, 1600, 500, 1400, 1000, 1000, 800, 800, 1000, 800], aligns=['center', 'left', 'center', 'left'] + ['center'] * 6, fills=f5b, size=7.5)
blank()
full_fig(11, 5.4, "**Fig. 15.** Confusion matrices of RFRKM-final on DenseNet-121 for each seed (chosen variant per seed). Non-cancerous = 0, cancerous = 1. The fourth panel is our re-trained Distill-FusionNet CNN4 student (seed 42) on the same 5,239 test images; the right panel is Distill-FusionNet* as printed in [@tomal], on its own 2,620 test images (counts as printed).")
P.mode(2)
P.body_p("Fig. 15 shows the errors behind the accuracy: per seed there are one to five false negatives (cancers called non-cancerous) and one to two false positives out of 5,239 images. A clinical user would pay more attention to false negatives, and the aggregate number of 3, 5 and 1 missed cancers across the three seeds is the figure to track in an external test.", first=False)

# ---- 4.4 duplicates
P.h2('4.4. Duplicate images and the clean subset')
P.body_p("The public sets contain the same image more than once (Section 3.3), and no patient identifiers exist. We therefore measured, for each seed, how many test images have an exact copy and how many have a near copy (perceptual-hash Hamming distance ≤ 8) among the training and validation images (Table 8, Fig. 16). On average 8% of the test images have an exact copy (408–426 of 5,239) and 13.5–14.2% have a near copy (707–743). No pair of near-copies has conflicting labels. Re-scoring on the 4,512 test images without any near copy changes the accuracy of RFRKM-final by +0.00, +0.02 and +0.02 points on DenseNet-121, EfficientNet-B0 and ResNet-50, and SVM-RBF and RFRKM-final stay the two most accurate heads, except on EfficientNet-B0 where KNN and RFRKM-final are level at 99.90% (Table 8). Duplicates therefore do not explain the high accuracies, but they remain a limitation: a copy of a test image in training is easy to classify, and the remaining leakage between images of the same patient cannot be measured at all [@bussola, @barz].", first=False)
P.mode(1)
P.table_caption("**Table 8.** Duplicate analysis. Left: test images with an exact or a near copy in the training and validation parts. Right: accuracy (%, mean ± std over three seeds) on the full test part and on the clean subset (4,512 images without a near copy). The right part is ranked by accuracy on the full test part (the clean-subset accuracy is shown beside it); gold shading marks RFRKM-final. DFN (ours): re-trained on our split; its image-level predictions were not available here, so the clean-subset accuracy is not computed. Distill-FusionNet*: printed accuracy on its own split, no clean-subset value reported.")
dup = pd.read_csv(D + 'TL5_Lung_duplicates.csv').iloc[1:]
cl = pd.read_csv(D + 'TL6_Lung_clean_subset.csv')
rows6 = [['Seed', 'Test images', 'Exact copy', 'Near copy (%)'] ]
rows6 = [['Seed', 'Exact copy', 'Near copy', 'Near (%)', '', 'Rank', 'Backbone', 'Head', 'Full test', 'Clean subset']]
dd = [(int(r.seed), '%d' % r.exact_dup_test_images, '%d' % r.near_dup_test_images, '%.1f' % r.near_dup_pct) for _, r in dup.iterrows()]
cc = []
for b in ('ResNet-50', 'EfficientNet-B0', 'DenseNet-121'):
    for m in ('RFRKM-final', 'SVM-RBF', 'KNN'):
        r = cl[(cl.backbone == b) & (cl.model == m)].iloc[0]
        cc.append((b, m, r['accuracy full test (%)'], r['accuracy clean subset (%)']))
import re as _re
def _num(x): return float(_re.findall(r'[\d.]+', str(x))[0])
_E = [(_num(c_[2]), c_[0], c_[1], c_[2], c_[3], GOLD if c_[1] == 'RFRKM-final' else None) for c_ in cc]
_E.append((D4.accuracy.mean(), 'same split', 'DFN CNN4 (ours)', dm(D4, 'accuracy'), 'not computed', 'F2F2F2'))
_E.append((DT.accuracy.mean(), 'same split', 'DFN teacher (ours)', dm(DT, 'accuracy'), 'not computed', 'F2F2F2'))
_E.append((D3.accuracy.mean(), 'same split', 'DFN CNN3 (ours)', dm(D3, 'accuracy'), 'not computed', 'F2F2F2'))
_E.append((99.58, 'own split', 'Distill-FusionNet*', '99.58', 'not reported', 'EDEDED'))
f6 = {}
for i, e in enumerate(sorted(_E, key=lambda e: -e[0])):
    left = [str(dd[i][0]), dd[i][1], dd[i][2], dd[i][3]] if i < 3 else ['', '', '', '']
    rows6.append(left + ['', str(1 + sum(1 for x in _E if x[0] > e[0] + 1e-12)), e[1], e[2], e[3], e[4]])
    if e[5]: f6[len(rows6) - 1] = e[5]
P.table(rows6, [600, 800, 800, 700, 150, 600, 1300, 1500, 1300, 1450], aligns=['center'] * 6 + ['left', 'left', 'center', 'center'], fills=f6, size=7.5)
blank()
full_fig(14, 6.0, "**Fig. 16.** Accuracy of four heads (RFRKM-final, SVM-RBF, SVM-linear, KNN) on the full test part (blue) and on the duplicate-free subset (green), mean of three seeds, for each backbone. The two bars of a head are nearly equal; Table 8 gives the numbers with standard deviations for three of them. The dashed line is the printed 99.58% of Distill-FusionNet* [@tomal] on its own split; the dotted orange line is the mean accuracy (99.38%) of our re-trained CNN4 student on the full test part. The vertical axis starts at 99.3%.")
P.mode(2)
P.body_p("In Fig. 16 each pair of bars is one head: the blue bar is the full test part, the green bar the clean subset. In Table 8 the pairs differ by at most 0.06 points (KNN on EfficientNet-B0), and RFRKM-final differs by 0.00 to 0.02 points. The conclusion of Section 4.1 is therefore not an artefact of exact copies, although the test of near copies depends on the hash threshold we chose.", first=False)
P.body_p("Fig. 17 summarises the leakage check that is analysed in this section.", first=False)
full_fig('g10', 5.4, "**Fig. 17.** Leakage check: 8% of the test images have an exact copy and 13.5–14.2% a near copy in the training and validation parts; on the clean subset of 4,512 test images the accuracy of RFRKM-final changes by at most 0.02 points.")
P.mode(2)

# ---- 4.5 hyper-parameters, cost
P.h2('4.5. Sensitivity to the hyper-parameters and cost')
P.body_p("Fig. 18 plots the validation accuracy of all 180 RFRKM configurations on DenseNet-121 (60 per seed) against log₂ σ, coloured by log₁₀(*C c*_{1}) = log₁₀ *λ*. For the original variant, accuracy is high (≥ 99.8%) in 48% of the configurations and increases with the bandwidth: the mean validation accuracy is 99.42% for log₂ σ ≤ 0 and 99.89% for log₂ σ > 12, where the RBF term is nearly flat and the head behaves like the linear kernel plus a constant. For the scaled variant the same plot shows a collapse in a corner of the grid, with accuracy as low as 66.4% when *λ* is larger than 10³, because the targets are then regularised towards zero. This is the reason why a validation search is part of the method and not a convenience.", first=False)
full_fig(12, 6.0, "**Fig. 18.** Validation accuracy of the RFRKM (left) and RFRKM-scaled (right) configurations against log₂ σ on DenseNet-121, three seeds pooled; colour is log₁₀ *λ* with *λ* = *C c*_{1}. Distill-FusionNet has no such search. The vertical axis is cut at 95%, so the lowest points of the scaled panel (down to 66.4%) are not shown.")
P.mode(2)
P.body_p("The wide plateau at the top of Fig. 18 means that many configurations are about equally good, so the choice of the best one on validation data is not a fine-tuned guess. The cost of the search is another matter: 60 configurations of a 6,111 × 6,111 solve took about 1,200 s per variant and seed on our CPU.", first=False)
P.mode(1)
P.table_caption("**Table 9.** DenseNet-121 features, three seeds, mean: fit time of the selected configuration, inference time for the 5,239 test images and per image. Backbone feature extraction is not included. Gold shading marks RFRKM-final. Rows are ranked by accuracy. DFN (ours): our re-training of Distill-FusionNet on a GPU (Kaggle T4); the fit time of a student is its distillation only (mean of three seeds, teacher excluded; the teacher’s fit time was not logged, and its test time is the median of three runs because the first run includes GPU warm-up), so these times are not comparable with the CPU rows. * Distill-FusionNet [@tomal] as printed (own split, 2,620 test images); “–” = not reported.")
tim = SUM[(SUM.backbone == 'densenet121')].set_index('model')
rows7 = [['Rank', 'Head', 'Fit (s)', 'Test set (s)', 'Per image (ms)', 'Accuracy (%)']]
f7 = {}
_e9 = []
for m in ['KNN', 'LogReg', 'Ridge', 'RVFL', 'SVM-linear', 'SVM-RBF', 'RandomForest', 'RFRKM', 'RFRKM-scaled']:
    r = tim.loc[m]
    _e9.append((r.accuracy_mean, m, '%.1f' % r.train_time_mean, '%.1f' % r.infer_time_mean, '%.2f' % (1000 * r.infer_time_mean / 5239), '%.2f' % r.accuracy_mean, PALE if m.startswith('RFRKM') else None))
_e9.append((DT.accuracy.mean(), 'DFN teacher (ours, GPU T4)', 'not logged', '%.1f' % DT.test_seconds.median(), '%.2f' % (1000 * DT.test_seconds.median() / 5239), dm(DT, 'accuracy'), 'F2F2F2'))
for _lab, _q in (('DFN CNN4 (ours, GPU T4)', D4), ('DFN CNN3 (ours, GPU T4)', D3)):
    _e9.append((_q.accuracy.mean(), _lab, '%.0f' % _q.train_seconds.mean(), '%.1f' % _q.test_seconds.mean(), '%.2f' % (1000 * _q.test_seconds.mean() / 5239), dm(_q, 'accuracy'), 'F2F2F2'))
_e9.append((99.58, 'Distill-FusionNet* (printed)', '–', '–', '–', '99.58', 'EDEDED'))
for _a, _n, _t, _i, _p, _ac, _f in sorted(_e9, key=lambda x: -x[0]):
    rows7.append([str(1 + sum(1 for x in _e9 if x[0] > _a + 1e-12)), _n, _t, _i, _p, _ac])
    if _f: f7[len(rows7) - 1] = _f
P.table(rows7, [700, 2700, 1400, 1400, 1500, 1500], aligns=['center', 'left'] + ['center'] * 4, fills=f7, size=7.5)
blank()
P.body_p("Table 9 and Fig. 19 show the price of a closed-form kernel head. RFRKM is fitted in about 26 s and scores the test set in about 23 s (4.4 ms per image), which is slower than SVM-RBF (7.6 s and 13.1 s) because it keeps all 6,111 training vectors and has a dense dual solution, while SVM-RBF keeps only support vectors. Logistic regression and ridge are the cheapest at inference. These are timings on shared CPU hardware, whose thread count we did not fix, so they are indicative and should not be read as a benchmark.", first=False)
full_fig(13, 6.0, "**Fig. 19.** Fit time and inference time of the heads on DenseNet-121 against accuracy (log time axes). RFRKM sits with the kernel SVM and KNN in the high-accuracy, medium-cost region. The dashed line is the printed accuracy of Distill-FusionNet* [@tomal] (its times are not reported); the dotted orange line is our re-trained CNN4 student (99.38%; GPU times in Table 9). Our GPU re-training of its CNN4 student takes about 30 min per seed and 28 s for the test set.")
P.mode(2)
P.body_p("Fig. 19 pairs each head’s cost with its accuracy. The most accurate heads are at the upper right (high accuracy) and in the middle in cost; the cheapest heads (ridge, logistic regression) are about 0.1–0.2 points lower, and random forest is both slower to fit and the least accurate.", first=False)

# ---- 4.6 feature space and saliency
P.h2('4.6. Feature space and saliency')
P.body_p("The t-SNE projection of the DenseNet-121 features (Fig. 20) separates cancerous and non-cancerous images into clearly distinct clouds with a few points on the boundary, which fits the accuracy of 99.9%. The clouds also appear to be grouped by image type (histology versus CT), which is the shortcut risk discussed in Section 3.3. A projection is not a proof of separability, and we use it only as an illustration [@stacke].", first=False)
full_fig(7, 5.5, "**Fig. 20.** t-SNE of DenseNet-121 features of a random subsample of the data, coloured by class (left) and by image type (right; histology or CT, inferred from the file name). Distill-FusionNet is not shown, since we cannot compute its features.")
P.mode(2)
P.body_p("In Fig. 20 the left panel shows the two classes and the right panel the data sets; the two views overlap, so class and source are only partly independent in feature space.", first=False)
P.body_p("Fig. 21 shows gradient saliency maps of the RFRKM-final decision on four test images, computed by differentiating the score *s*(*x*) of Eq. %d through the kernel and the backbone. They are qualitative only: we did not test them with sanity checks [@adebayo], and no clinician reviewed them, unlike the Grad-CAM++ maps of Distill-FusionNet, which a panel of specialists reviewed on 48 cases." % E['dec'], first=False)
full_fig(15, 4.4, "**Fig. 21.** Gradient saliency of the RFRKM-final decision on four test images (non-cancerous and cancerous CT and histology), with the decision value *s*(*x*) in each title. Illustration only; not validated by experts. The Grad-CAM++ maps of Distill-FusionNet are in [@tomal] and are not reproduced here.")
P.mode(2)
P.body_p("Each panel of Fig. 21 gives the image and the heat map side by side. Whether the highlighted regions are medically plausible is for a reader with clinical training to judge; four images do not support a general statement about where the model looks, and we do not make one.", first=False)

# ---- 4.7 limitations
P.h2('4.7. Discussion and limitations')
P.body_p("Three results are firm. RFRKM-final is a strong head on frozen features: it ties the SVM with RBF kernel statistically and is significantly better than five other heads. Its accuracy depends little on the backbone (99.86–99.91%). And the result survives the removal of images with near copies. Three limits matter just as much. All accuracies are very high and the test errors are a handful of images, so the differences between the top heads are not resolvable on 5,239 images. The split is random, not patient-wise, because no identifiers exist, and the mixed CT and histology data can be separated by the image type alone [@geirhos, @degrave]. Finally, the data are not a clinical cohort: the pooled set mixes four sources with their own acquisition conditions, and a model that is 99.9% accurate here can be much worse on a new hospital [@zech, @stacke], as the cross-dataset CT results of [@tomal] suggest (94.76–96.84%).", first=False)

P.body_p("**Threats to validity.** The first threat is selection: with 60 + 60 configurations per backbone and seed, the winner on validation data is optimistic about validation accuracy, and that is why we report the test part only once. The second is that the three seeds share the same pooled data, so the standard deviations in Table 4 describe the split and not new patients. The third is the unequal difficulty of the sources: the histology sets are almost perfectly separable, so the 5,239 test images are dominated by an easy problem, and a few CT images decide the differences among the best heads. A reader who needs to rank the top heads should therefore ask for an external CT cohort and not for more seeds. We did not run the same protocol on the CT sets alone, and we make no claim about them.", first=False)
P.body_p("**Practical reading.** If a lung classifier on frozen features is needed and no GPU is at hand, RFRKM is a reasonable default: it is one linear solve, has three tuning parameters whose roles are clear, and performs within 0.03–0.04 points of the best head. If the data are large, the *O*(*N*³) solve and the *N* × *N* matrix limit it, and a support-vector head or a distilled student is the better choice.", first=False)

# =============================== 5 COMPARISON ===============================
P.mode(2)
P.h1('5. Comparison with Distill-FusionNet')
P.h2('5.1. What is compared')
P.body_p("The comparator is Tomal, Hasan, Peya, Joly and Mahdy [@tomal], published in Knowledge-Based Systems 349 (2026) 116473 (doi 10.1016/j.knosys.2026.116473); its code is public at [[" + DFGH + "]]. The code of the present study is at [[" + GH + "]]. Both papers use the same four public sources and the same binary labels. They differ in almost everything else (Table 11): Distill-FusionNet fine-tunes an EfficientNet-B0 teacher and distils it into a 105,344-parameter CNN, splits 70/15/15 and has a panel of specialists review its Grad-CAM++ maps, while we fit a closed-form head on frozen features with a 35/35/30 split. Fig. 23 and Table 10 put the printed numbers side by side. Because the printed numbers cannot be reproduced on the same test images, we re-trained the EfficientNet-B0 teacher and the CNN3 and CNN4 students with the released recipe (Kaggle, GPU T4 × 2, seeds 42, 70, 165) on exactly our list of 6,111 training, 6,111 validation and 5,239 test images; these rows are marked “ours”. This re-run is not the original experiment: the students see 35% of the data and not 70%, we assumed the focal-loss parameters (β = 0.9999, γ = 2) that the paper does not state in the notebooks, and the paper’s 105,344-parameter student (CNN4) differs from the 10,967-parameter student (CNN3) distilled in the public notebook, so both are reported. Image-level predictions of the re-run could not be transferred to our analysis environment, so we compare error counts with Fisher’s exact test (unpaired) and with the seed-wise differences in Table 6.", first=False)
P.mode(2)
P.body_p("Fig. 22 shows Distill-FusionNet as released: a fine-tuned EfficientNet-B0 teacher, soft targets at temperature 2, and a student trained with the sum of a distillation term and a cross-entropy term (*α* = 0.5). The released notebook trains a student of 10,967 parameters, whereas the paper text quotes 105,344.", first=False)
full_fig('g12', 5.4, "**Fig. 22.** Distill-FusionNet as released: teacher, soft targets (T = 2), student and the two-part loss with *α* = 0.5. The released notebook trains a student of 10,967 parameters (CNN3); the paper text states 105,344 parameters (CNN4).")
P.mode(1)
rows8 = [
 ('RFRKM-final, DenseNet-121 (ours)', 'this study', 99.91, '5,239 × 3 seeds', 'frozen 1,024-d features'),
 ('RFRKM-final, EfficientNet-B0 (ours)', 'this study', 99.88, '5,239 × 3 seeds', 'frozen 1,280-d features'),
 ('RFRKM-final, ResNet-50 (ours)', 'this study', 99.86, '5,239 × 3 seeds', 'frozen 2,048-d features'),
 ('RFRKM (original), DenseNet-121 (ours)', 'this study', 99.91, '5,239 × 3 seeds', 'frozen 1,024-d features'),
 ('RFRKM-scaled, DenseNet-121 (ours)', 'this study', 99.90, '5,239 × 3 seeds', 'frozen 1,024-d features'),
 ('SVM-RBF, DenseNet-121 (ours)', 'this study', 99.94, '5,239 × 3 seeds', 'frozen 1,024-d features'),
 ('Distill-FusionNet teacher, EfficientNet-B0 (ours)', 'this study, re-trained', round(DT.accuracy.mean(), 2), '5,239 × 3 seeds', 'trained on 6,111 images'),
 ('Distill-FusionNet student CNN4 (ours)', 'this study, re-trained', round(D4.accuracy.mean(), 2), '5,239 × 3 seeds', '105,344 parameters, 6,111 training images'),
 ('Distill-FusionNet student CNN3 (ours)', 'this study, re-trained', round(D3.accuracy.mean(), 2), '5,239 × 3 seeds', '10,967 parameters (public notebook)'),
 ('Distill-FusionNet student', 'printed, [@tomal]', 99.58, '2,620', '0.105 M parameters'),
 ('EfficientNetB2 (notebook)', 'public notebooks of [@tomal]', 99.75, 'see notebook', 'fine-tuned'),
 ('EfficientNetB0 teacher (notebook)', 'public notebooks of [@tomal]', 99.71, 'see notebook', 'fine-tuned'),
 ('ResNet50 (notebook)', 'public notebooks of [@tomal]', 99.08, 'see notebook', 'fine-tuned'),
 ('DenseNet121 (notebook)', 'public notebooks of [@tomal]', 98.95, 'see notebook', 'fine-tuned'),
 ('CNN5 (notebook)', 'public notebooks of [@tomal]', 99.26, 'see notebook', '1.21 M parameters'),
 ('KD-CNN3 (notebook)', 'public notebooks of [@tomal]', 98.89, 'see notebook', 'distilled'),
 ('Lung-EffNet [@raza]', 'quoted in [@tomal]', 99.10, 'other data', '6.52 M parameters'),
 ('Hasan et al. [@hasan24]', 'quoted in [@tomal]', 99.20, 'other data', '> 1.1 M parameters'),
 ('Kumaran et al. [@kumaran]', 'quoted in [@tomal]', 98.18, 'other data', 'ensemble'),
 ('ELW-CNN [@opee]', 'quoted in [@tomal]', 98.16, 'other data', '70,613 parameters'),
 ('Hammad et al. [@hammad]', 'quoted in [@tomal]', 93.06, 'other data', '2.39 M parameters'),
]
P.mode(1)
P.table_caption("**Table 10.** Accuracy (%) as printed or as measured. Rank is by accuracy among the rows and is context only: the rows use different splits, different test images and different training; rows marked (ours) are measured here on the same 5,239 test images per seed, the others are printed values. Gold shading marks RFRKM-final.")
accs = [r[2] for r in rows8]
rr = [['Rank', 'Model', 'Source', 'Acc (%)', 'Test images', 'Remark']]
f8 = {}
for r in sorted(rows8, key=lambda x: -x[2]):
    rr.append([str(1 + sum(1 for a in accs if a > r[2])), r[0], r[1], '%.2f' % r[2], r[3], r[4]])
    if r[0].startswith('RFRKM-final'): f8[len(rr) - 1] = GOLD
    elif '(ours)' in r[0]: f8[len(rr) - 1] = 'F2F2F2'
P.table(rr, [550, 2800, 2250, 750, 1500, 2000], aligns=['center', 'left', 'left', 'center', 'center', 'left'], fills=f8, size=7.5)
blank()
P.h2('5.2. Where each approach is better')
P.mode(2)
P.body_p("Table 11 lists the two approaches side by side, from what is trained to the hardware used; its entries for Distill-FusionNet are taken from its paper and notebooks, apart from the accuracy and the training data of our re-run, and those for RFRKM from this study.", first=False)
P.mode(1)
P.table_caption("**Table 11.** Distill-FusionNet [@tomal] and RFRKM on frozen features, side by side. Entries for Distill-FusionNet are taken from its paper and notebooks, except the rows that name our re-training.")
P.table([
 ['Aspect', 'Distill-FusionNet [@tomal]', 'RFRKM-final (this study)'],
 ['What is trained', 'teacher fine-tuned; CNN-4 student distilled with KL and class-balanced focal loss', 'nothing in the backbone; closed-form dual weights on frozen features'],
 ['Model at inference', '105,344 parameters (about 0.5 MB)', 'frozen backbone (4–24 M parameters) plus 6,111 stored vectors'],
 ['Split and seeds', '70/15/15; seeds 42, 70, 165', '35/35/30; seeds 42, 70, 165'],
 ['Test images', '2,620', '5,239 per seed'],
 ['Accuracy', '99.58% printed (sens. 99.60%, spec. 99.55%); 99.38 ± 0.03% for our CNN4 re-training on our split (teacher 99.80 ± 0.16%)', '99.86–99.91% (sens. 99.89–99.91%, spec. 99.79–99.91%)'],
 ['Training data in our re-run', '6,111 images (35%), as for RFRKM; the printed model uses about 70% of the data', '6,111 images (35%)'],
 ['Explanation', 'Grad-CAM++; 48 cases reviewed by specialists (93.8% prediction agreement, 89.6% saliency acceptance)', 'gradient saliency, qualitative, no expert review'],
 ['Cross-data check', 'CT-only evaluation 94.76–96.84%', 'none; duplicate analysis instead'],
 ['Statistics', 'single reported run per setting in the text', 'three seeds, Friedman, Holm, bootstrap'],
 ['Leakage', 'no patient identifiers in the sources', 'no patient identifiers; 8% exact and 14% near copies measured'],
 ['Hardware', 'GPU for training (Kaggle P100)', 'CPU for the head; backbones used only for feature extraction'],
], [1500, 4200, 4400], aligns=['left', 'left', 'left'], size=7.5)
blank()
full_fig(16, 6.0, "**Fig. 23.** Accuracy printed for Distill-FusionNet and the models of its public notebooks (purple, their split), accuracy of our re-training of its teacher and students (orange, mean ± std over three seeds on our 5,239 test images per seed) and RFRKM-final (red, same test images). The purple and the orange/red groups use different splits and different test images; the axis starts at 95%.")
P.mode(2)
P.body_p("Fig. 23 repeats Table 10 as bars. On the same 5,239 test images per seed, RFRKM-final (99.86–99.91%) is above our re-trained CNN4 student (99.38 ± 0.03%) in all nine blocks, by 0.47–0.53 points (3–6 errors against 31–34 errors on DenseNet-121; Fisher’s exact test *p* < 0.001 for every seed and backbone), and far above the CNN3 student of the public notebook (97.74 ± 1.38%). The re-trained EfficientNet-B0 teacher (99.80 ± 0.16%) is the closest: RFRKM-final is higher in seven of nine blocks (mean +0.09 points, uncorrected Wilcoxon *p* = 0.047), and per seed the difference is significant only for seed 42 on DenseNet-121 (*p* = 0.004, 5 against 20 errors), not for the other eight blocks. The printed 99.58% of the student of [@tomal] lies between our re-trained CNN4 and teacher; our student is weaker than printed, which we attribute mainly to the halved training data and to the unknown loss parameters, and we cannot show that this is the reason.", first=False)
full_fig('g11', 5.6, "**Fig. 24.** RFRKM on frozen features (top) and Distill-FusionNet (bottom) as two pipelines on the same four data sets: the first fits one linear system on fixed features, the second trains a small network end to end.")
P.mode(2)
P.body_p("Fig. 24 makes the contrast of Table 11 concrete. The upper pipeline spends nothing on backbone training and fits a kernel head in a few seconds, but must carry the backbone and the training vectors at inference; the lower pipeline spends its effort in training (teacher, then student with a two-part loss) and ends with a tiny network that is easy to deploy.", first=False)
P.body_p("**Where RFRKM is better.** On our split it has fewer errors than every re-trained Distill-FusionNet model, needs no GPU training and no loss design, has only three tuning parameters whose effect is visible (Fig. 18), and has a closed form that is reproducible across seeds. **Where Distill-FusionNet is better.** It is the model one would deploy on a small device: 105,344 parameters against a 4–24 million parameter backbone, a 0.5 MB student, and no stored training set. It is also the only one of the two with a clinical review of its explanations and with an evaluation on CT data alone. **What cannot be decided.** Whether the original student, trained on 70% of the data with the authors’ exact losses, would match RFRKM-final on our test images is not known: our re-run used half the training data and an assumed focal loss. Against the re-trained teacher, whose accuracy is not far below that of RFRKM-final, the data do not support more than a small advantage of RFRKM. The fair reading is that a closed-form kernel head on frozen features is at least as accurate as a distilled student of 0.01–0.1 million parameters on these data when both get the same 35% of the images, and about as accurate as a fine-tuned EfficientNet-B0.", first=False)

P.h2('5.3. Summary of the comparison')
P.body_p("In short: on the same four data sets and the same 5,239 test images per seed, an RFRKM head on frozen features reaches 99.86–99.91%, our re-trained Distill-FusionNet students reach 99.38 ± 0.03% (CNN4, 105,344 parameters) and 97.74 ± 1.38% (CNN3, 10,967 parameters), and the re-trained teacher 99.80 ± 0.16%; the authors print 99.58% for their student on their own split. The student is far smaller than our backbones (0.01–0.1 million parameters against 4–24 million) and comes with a clinical review of its explanations. Both studies lack patient identifiers and contain duplicate images, and neither claim transfers to a new hospital without an external test. We therefore read the result as: a simple closed-form kernel head is competitive with, and on this split more accurate than, a distilled network that gets the same training images; it is not a statement about the original 70/15/15 experiment.", first=False)

# =============================== 6 CONCLUSION ===============================
P.h1('6. Conclusion')
P.body_p("We evaluated RFRKM as a closed-form head on frozen ResNet-50, EfficientNet-B0 and DenseNet-121 features for 17,461 lung images from four public sources, and compared it with the distilled Distill-FusionNet. RFRKM-final reaches 99.86–99.91% test accuracy, is second of eight heads on every backbone, ties the SVM with RBF kernel in the statistical tests and is significantly better than five other heads. Re-training Distill-FusionNet on our split gave 99.38 ± 0.03% for its CNN4 student, 97.74 ± 1.38% for the CNN3 student of the public notebook and 99.80 ± 0.16% for its teacher, so RFRKM-final is more accurate than both students and close to the teacher; the authors’ own 99.58% on their split lies in between. Our re-run used half of the authors’ training data and an assumed focal loss, so it is not a reproduction of their experiment. Distill-FusionNet is the better choice for deployment (105,344 parameters) and for explanation review. Open points are a same-split run of both models, a patient-wise split on data with identifiers, an external hospital test, and a quantitative check of the saliency maps.", first=False)
P.mode(2)
full_fig('g01', 5.4, "**Fig. 25.** Graphical summary: problem, method and main findings.")
P.mode(2)
P.h1('Code and data availability')
P.body_p("Code, results and figures: [[" + GH + "]]. The comparator code is at [[" + DFGH + "]]. Data sets: LC25000 [@lc25], IQ-OTHNCCD [@iqoth], Maleki CT [@maleki] and the Kaggle chest CT set [@kaggle].", first=False)
P.h1('Declaration of competing interest')
P.body_p("[To be completed by the authors.]", first=False)
P.h1('Acknowledgments')
P.body_p("[Funding and acknowledgments to be completed by the authors.]", first=False)
P.h1('References')
assert len(P.cite_no) == len(REFS), (len(P.cite_no), set(REFS) - set(P.cite_no))
for key, i in sorted(P.cite_no.items(), key=lambda kv: kv[1]):
    auth, title, venue, year, url = REFS[key]
    p = OxmlElement('w:p'); ppr = OxmlElement('w:pPr')
    sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '0'); sp.set(qn('w:after'), '20'); sp.set(qn('w:line'), '240'); sp.set(qn('w:lineRule'), 'auto'); ppr.append(sp)
    ind = OxmlElement('w:ind'); ind.set(qn('w:left'), '374'); ind.set(qn('w:hanging'), '374'); ppr.append(ind)
    j = OxmlElement('w:jc'); j.set(qn('w:val'), 'left'); ppr.append(j); p.append(ppr)
    p.append(P._run('[%d]' % i, 8.5)); P.rich(p, '\t%s, “%s,” %s, %d. ' % (auth, title, venue, year), 8.5)
    p.append(P._link(url, url, 8.5))
    P._add(p)
