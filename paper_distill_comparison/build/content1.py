# -*- coding: utf-8 -*-
import json
from eqs import EQS
E = {n: i + 1 for i, (n, _) in enumerate(EQS)}
GH = "https://github.com/Vansh-lab/Vansh-lab-RFRKM-main-lungs-and-brest-dataset"
DFGH = "https://github.com/talatmcc/advanced-lung-cancer-detection"

TITLE = "RFRKM on Frozen Deep Features for Lung Cancer Classification and Its Comparison with Distill-FusionNet on the Same Four Public CT and Histopathology Data Sets"
SHORT = "RFRKM versus Distill-FusionNet for lung cancer classification"

HIGHLIGHTS = [
    "A closed-form random feature-driven restricted kernel machine (RFRKM) head is tested on frozen ResNet-50, EfficientNet-B0 and DenseNet-121 features for lung cancer on 17,461 CT and histology images.",
    "RFRKM-final reaches 99.86–99.91% test accuracy (three seeds, 5,239 test images) and is the second best of eight heads on every backbone; SVM-RBF is a little higher, but not significantly so (Holm p = 0.117).",
    "Re-trained on our split, the Distill-FusionNet students reach 99.38 ± 0.03% (CNN4) and 97.74 ± 1.38% (CNN3) and its teacher 99.80 ± 0.16%, against 99.86–99.91% for RFRKM-final; the printed 99.58% is on another split.",
    "About 8% of test images have a byte-identical copy in the training or validation part (14% near-identical); on the duplicate-free subset the accuracy of RFRKM-final changes by at most 0.02 points. Code is public on GitHub.",
]

KEYWORDS = ["Restricted kernel machine", "Random features", "Lung cancer", "CT and histopathology", "Knowledge distillation", "Frozen features", "Duplicate images"]

ABSTRACT = ("Random feature-driven restricted kernel machines (RFRKM) were proposed by Quadir and Tanveer for hyperspectral images. We use their public code as a closed-form classification head "
"on frozen ImageNet features for binary lung cancer classification, and compare it with Distill-FusionNet, a distilled 105,344-parameter CNN reported by Tomal et al. for the same four public data sets "
"(IQ-OTHNCCD, LC25000, the Maleki CT set and the Kaggle chest CT set, 17,461 images in all). On a stratified 35/35/30% split with seeds 42, 70 and 165, RFRKM-final reaches 99.91 ± 0.03% test accuracy on DenseNet-121 features, "
"99.88 ± 0.08% on EfficientNet-B0 and 99.86 ± 0.06% on ResNet-50, with ROC-AUC of 1.000 and an MCC of 0.997–0.998. It ranks second of eight heads on every backbone behind the SVM with RBF kernel; "
"the difference to the SVM is not significant after Holm correction, while RFRKM-final is significantly better than five other heads. "
"The Distill-FusionNet paper prints 99.58% for its student on its own 70/15/15 split; re-trained with its released recipe on our split and test images (with half of its training data), its students reach 99.38 ± 0.03% (CNN4) and 97.74 ± 1.38% (CNN3) and its teacher 99.80 ± 0.16%, below RFRKM-final in nearly all blocks, and we state the differences in protocol throughout. "
"The student is far smaller (0.105 million parameters against a 4–24 million parameter frozen backbone), whereas RFRKM needs no gradient training and is fitted in about 26 s on a CPU. "
"About 8% of our test images have an exact and 14% a near-exact copy in the training or validation part, because the public sets contain duplicates and carry no patient identifiers; accuracies on the duplicate-free subset are the same within 0.03 points. Code: " + GH)

# ------------------------------------------------------------------ references
_pool = json.load(open('pool.json', encoding='utf8'))
REFS = {k: tuple(v) for k, v in _pool.items()}
_new = {
 'tomal': ("M. T. M. Tomal, M. J. Hasan, Z. J. Peya, N. A. Joly, and M. R. C. Mahdy", "Distill-FusionNet: Lightweight and interpretable deep learning for cross-domain lung cancer diagnosis", "Knowl.-Based Syst., vol. 349, art. 116473", 2026, "https://doi.org/10.1016/j.knosys.2026.116473"),
 'hinton': ("G. Hinton, O. Vinyals, and J. Dean", "Distilling the knowledge in a neural network", "arXiv:1503.02531", 2015, "https://arxiv.org/abs/1503.02531"),
 'gou': ("J. Gou, B. Yu, S. J. Maybank, and D. Tao", "Knowledge distillation: A survey", "Int. J. Comput. Vis., vol. 129, pp. 1789–1819", 2021, "https://doi.org/10.1007/s11263-021-01453-z"),
 'gcampp': ("A. Chattopadhay, A. Sarkar, P. Howlader, and V. N. Balasubramanian", "Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks", "in Proc. IEEE WACV, pp. 839–847", 2018, "https://doi.org/10.1109/WACV.2018.00097"),
 'gradcam': ("R. R. Selvaraju et al.", "Grad-CAM: Visual explanations from deep networks via gradient-based localization", "in Proc. IEEE ICCV, pp. 618–626", 2017, "https://doi.org/10.1109/ICCV.2017.74"),
 'lc25': ("A. A. Borkowski, M. M. Bui, L. B. Thomas, C. P. Wilson, L. A. DeLand, and S. M. Mastorides", "Lung and colon cancer histopathological image dataset (LC25000)", "arXiv:1912.12142", 2019, "https://arxiv.org/abs/1912.12142"),
 'iqoth': ("H. Alyasriy", "The IQ-OTHNCCD lung cancer dataset", "Mendeley Data, v1", 2020, "https://doi.org/10.17632/bhmdr45bh2.1"),
 'maleki': ("N. Maleki", "CT-scan images", "Mendeley Data, v3", 2020, "https://doi.org/10.17632/p2r42nm2ty.3"),
 'kaggle': ("M. Hany", "Chest CT-scan images dataset", "Kaggle data set", 2024, "https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images"),
 'raza': ("R. Raza, F. Zulfiqar, M. O. Khan, M. Arif, A. Alvi, M. A. Iftikhar, and T. Alam", "Lung-EffNet: Lung cancer classification using EfficientNet from CT-scan images", "Eng. Appl. Artif. Intell., vol. 126, art. 106902", 2023, "https://doi.org/10.1016/j.engappai.2023.106902"),
 'hasan24': ("M. A. Hasan, F. Haque, S. R. Sabuj, H. Sarker, M. O. F. Goni, F. Rahman, and M. M. Rashid", "An end-to-end lightweight multi-scale CNN for the classification of lung and colon cancer with XAI integration", "Technologies, vol. 12, no. 4, art. 56", 2024, "https://doi.org/10.3390/technologies12040056"),
 'opee': ("S. A. Opee, A. A. Eva, A. T. Noor, S. M. Hasan, and M. Mridha", "ELW-CNN: An extremely lightweight convolutional neural network for enhancing interoperability in colon and lung cancer identification using explainable AI", "Healthc. Technol. Lett., vol. 12, art. e12122", 2025, "https://pubmed.ncbi.nlm.nih.gov/39845172/"),
 'pavel': ("M. A. Pavel, R. Islam, S. B. Babor, R. Mehadi, and R. Khan", "Non-small cell lung cancer detection through knowledge distillation approach with teaching assistant", "PLoS ONE, vol. 19, art. e0306441", 2024, "https://doi.org/10.1371/journal.pone.0306441"),
 'zheng': ("Z. Zheng, H. Yao, C. Lin, K. Huang, L. Chen, Z. Shao, H. Zhou, and G. Zhao", "KD_ConvNeXt: Knowledge distillation-based image classification of lung tumor surgical specimen sections", "Front. Genet., vol. 14, art. 1254435", 2023, "https://doi.org/10.3389/fgene.2023.1254435"),
 'kumaran': ("Y. Kumaran S, J. J. Jeya, T. R. Mahesh, S. B. Khan, S. Alzahrani, and M. Alojail", "Explainable lung cancer classification with ensemble transfer learning of VGG16, ResNet50 and InceptionV3 using Grad-CAM", "BMC Med. Imaging, vol. 24, art. 176", 2024, "https://doi.org/10.1186/s12880-024-01345-x"),
 'musthafa': ("M. M. Musthafa, I. Manimozhi, T. R. Mahesh, and S. Guluwadi", "Optimizing double-layered convolutional neural networks for efficient lung cancer classification through hyperparameter optimization and advanced image pre-processing techniques", "BMC Med. Inform. Decis. Mak., vol. 24, art. 142", 2024, "https://doi.org/10.1186/s12911-024-02553-9"),
 'thanoon': ("M. A. Thanoon, M. A. Zulkifley, M. A. A. Mohd Zainuri, and S. R. Abdani", "A review of deep learning techniques for lung cancer screening and diagnosis based on CT images", "Diagnostics, vol. 13, no. 16, art. 2617", 2023, "https://doi.org/10.3390/diagnostics13162617"),
 'tian': ("L. Tian et al.", "Precise and automated lung cancer cell classification using deep neural network with multiscale features and model distillation", "Sci. Rep., vol. 14, art. 10471", 2024, "https://doi.org/10.1038/s41598-024-61101-7"),
 'hammad': ("M. Hammad, M. ElAffendi, A. A. A. El-Latif, A. A. Ateya, G. Ali, and P. Plawiak", "Explainable AI for lung cancer detection via a custom CNN on CT images", "Sci. Rep., vol. 15, art. 12707", 2025, "https://doi.org/10.1038/s41598-025-97645-5"),
 'shah': ("A. A. Shah, H. A. M. Malik, A. Muhammad, A. Alourani, and Z. A. Butt", "Deep learning ensemble 2D CNN approach towards the detection of lung cancer", "Sci. Rep., vol. 13, art. 2987", 2023, "https://doi.org/10.1038/s41598-023-29656-z"),
 'noman': ("M. Z. I. Noman, K. Sati, M. A. Yousuf, S. Aloteibi, and M. A. Moni", "LungCT-Net: An explainable transfer learning-based robust ensemble model for lung cancer diagnosis", "Knowl.-Based Syst., vol. 324, art. 113854", 2025, "https://doi.org/10.1016/j.knosys.2025.113854"),
 'alif': ("S. S. Alif, N. A. Promise, F. A. Abid, and A. N. Zereen", "DCSNet: A lightweight knowledge distillation-based model with explainable AI for lung cancer diagnosis from histopathological images", "arXiv:2505.09334", 2025, "https://arxiv.org/abs/2505.09334"),
 'khan': ("S. U. R. Khan, M. N. Asim, S. Vollmer, and A. Dengel", "Dynamic weight adjustment for knowledge distillation: Leveraging vision transformer for high-accuracy lung cancer detection and real-time deployment", "arXiv:2510.20438", 2025, "https://arxiv.org/abs/2510.20438"),
 'ardila': ("D. Ardila et al.", "End-to-end lung cancer screening with three-dimensional deep learning on low-dose chest computed tomography", "Nat. Med., vol. 25, pp. 954–961", 2019, "https://doi.org/10.1038/s41591-019-0447-x"),
 'coudray': ("N. Coudray et al.", "Classification and mutation prediction from non-small cell lung cancer histopathology images using deep learning", "Nat. Med., vol. 24, pp. 1559–1567", 2018, "https://doi.org/10.1038/s41591-018-0177-5"),
 'sandler': ("M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen", "MobileNetV2: Inverted residuals and linear bottlenecks", "in Proc. IEEE/CVF CVPR, pp. 4510–4520", 2018, "https://doi.org/10.1109/CVPR.2018.00474"),
 'rudin': ("C. Rudin", "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead", "Nat. Mach. Intell., vol. 1, pp. 206–215", 2019, "https://doi.org/10.1038/s42256-019-0048-x"),
 'adebayo': ("J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim", "Sanity checks for saliency maps", "in Advances in Neural Information Processing Systems 31", 2018, "https://arxiv.org/abs/1810.03292"),
 'barz': ("B. Barz and J. Denzler", "Do we train on test data? Purging CIFAR of near-duplicates", "J. Imaging, vol. 6, no. 6, art. 41", 2020, "https://doi.org/10.3390/jimaging6060041"),
 'majumder': ("S. Majumder, N. Gautam, A. Basu, A. Sau, Z. W. Geem, and R. Sarkar", "MENet: A Mitscherlich function based ensemble of CNN models to classify lung cancer using CT scans", "PLoS ONE, vol. 19, art. e0298527", 2024, "https://doi.org/10.1371/journal.pone.0298527"),
 'cui': ("Y. Cui, M. Jia, T.-Y. Lin, Y. Song, and S. Belongie", "Class-balanced loss based on effective number of samples", "in Proc. IEEE/CVF CVPR, pp. 9268–9277", 2019, "https://doi.org/10.1109/CVPR.2019.00949"),
 'focal': ("T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár", "Focal loss for dense object detection", "IEEE Trans. Pattern Anal. Mach. Intell., vol. 42, no. 2, pp. 318–327", 2020, "https://doi.org/10.1109/TPAMI.2018.2858826"),
 'dekoning': ("H. J. de Koning et al.", "Reduced lung-cancer mortality with volume CT screening in a randomized trial", "N. Engl. J. Med., vol. 382, pp. 503–513", 2020, "https://doi.org/10.1056/NEJMoa1911793"),
 'siegel': ("R. L. Siegel, A. N. Giaquinto, and A. Jemal", "Cancer statistics, 2024", "CA Cancer J. Clin., vol. 74, no. 1, pp. 12–49", 2024, "https://doi.org/10.3322/caac.21820"),
 'travis': ("W. D. Travis et al.", "The 2015 World Health Organization classification of lung tumors: Impact of genetic, clinical and radiologic advances since the 2004 classification", "J. Thorac. Oncol., vol. 10, no. 9, pp. 1243–1260", 2015, "https://doi.org/10.1097/JTO.0000000000000630"),
 'stacke': ("K. Stacke, G. Eilertsen, J. Unger, and C. Lundström", "Measuring domain shift for deep learning in histopathology", "IEEE J. Biomed. Health Inform., vol. 25, no. 2, pp. 325–336", 2021, "https://doi.org/10.1109/JBHI.2020.3032060"),
 'zech': ("J. R. Zech et al.", "Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study", "PLoS Med., vol. 15, no. 11, art. e1002683", 2018, "https://doi.org/10.1371/journal.pmed.1002683"),
 'degrave': ("A. J. DeGrave, J. D. Janizek, and S.-I. Lee", "AI for radiographic COVID-19 detection selects shortcuts over signal", "Nat. Mach. Intell., vol. 3, pp. 610–619", 2021, "https://doi.org/10.1038/s42256-021-00338-7"),
 'geirhos': ("R. Geirhos et al.", "Shortcut learning in deep neural networks", "Nat. Mach. Intell., vol. 2, pp. 665–673", 2020, "https://doi.org/10.1038/s42256-020-00257-z"),
 'wainberg': ("M. Wainberg, B. Alipanahi, and B. J. Frey", "Are random forests truly the best classifiers?", "J. Mach. Learn. Res., vol. 17, no. 110, pp. 1–5", 2016, "https://jmlr.org/papers/v17/15-374.html"),
 'hossain': ("M. S. Hossain, N. Basak, M. A. Mollah, M. Nahiduzzaman, M. Ahsan, and J. Haider", "Ensemble-based multiclass lung cancer classification using hybrid CNN-SVD feature extraction and selection method", "PLoS ONE, vol. 20, art. e0318219", 2025, "https://doi.org/10.1371/journal.pone.0318219"),
}
REFS.update(_new)
assert min(r[3] for r in REFS.values()) >= 2015
