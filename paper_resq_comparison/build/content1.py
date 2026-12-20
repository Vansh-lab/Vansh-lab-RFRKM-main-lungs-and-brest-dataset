# -*- coding: utf-8 -*-
from eqs import EQS
E = {n: i + 1 for i, (n, _) in enumerate(EQS)}
GH = "https://github.com/Vansh-lab/Vansh-lab-RFRKM-main-lungs-and-brest-dataset"

TITLE = "RFRKM for Breast Histopathology Classification and Its Same-Data Comparison with the Hybrid Quantum Network ResQ on BreakHis and Bioimaging 2015"
SHORT = "RFRKM versus ResQ on BreakHis and Bioimaging 2015"

HIGHLIGHTS = [
    "A closed-form random feature-driven restricted kernel machine (RFRKM) head is tested on BreakHis (patient-wise splits) and Bioimaging2015 (BI, 5-fold).",
    "On identical BreakHis splits RFRKM-final is 0.94 points above the hybrid quantum network ResQ-50 (95% CI 0.28 to 1.61) and 1.17 points above ResNet-50.",
    "With frozen Phikon-v2 features RFRKM-final reaches 91.23% on BI, tied with SVM-RBF (difference 0.70 points, p = 0.774); on BreakHis seven standard classifiers are more accurate.",
    "A duplicated BreakHis patient is reported; all code is public on GitHub.",
]

KEYWORDS = ["Restricted kernel machine", "Random features", "Breast histopathology", "Transfer learning", "Hybrid quantum network", "Patient-wise evaluation", "Data leakage"]

ABSTRACT = ("Random feature-driven restricted kernel machines (RFRKM) were proposed by Quadir and Tanveer for hyperspectral images. We study their public code as a closed-form classification head "
"for benign-versus-malignant breast histology on BreakHis (7,909 images, patient-wise splits, 20 runs) and Bioimaging2015 (BI, 285 images, 5-fold cross-validation), and compare it with the hybrid classical–quantum network "
"ResQ-50 and its classical ResNet-50 (both re-run on the same splits), with the accuracies printed in the ResQ paper, and with seven standard classifiers that receive the same features and tuning budget. "
"With the pre-registered fused convolutional features RFRKM-final reaches 87.80% on BreakHis against 86.95% for ResQ-50 and 86.70% for ResNet-50 (paired differences +0.94 and +1.17 points, both significant after Holm correction); "
"on BI it reaches 88.42%. With frozen Phikon-v2 features it reaches 88.70% on BreakHis and 91.23% on BI, where the SVM with RBF kernel (90.53%) is statistically tied. "
"The advantage over ResQ is therefore established on identical splits, but it is shared by ridge regression, RVFL and support vector machines on the same features, and our ResQ re-runs on BI do not reproduce the published values. "
"We also report that patient 14-13412 of BreakHis is stored twice, which affects patient-wise splits. Code: " + GH)

def refs():
    R = []
    def a(auth, title, venue, year, url):
        R.append((auth, title, venue, year, url))
    a("J. Yosinski, J. Clune, Y. Bengio, and H. Lipson", "How transferable are features in deep neural networks?", "in Advances in Neural Information Processing Systems 27", 2014, "https://arxiv.org/abs/1411.1792")
    a("A. S. Razavian, H. Azizpour, J. Sullivan, and S. Carlsson", "CNN features off-the-shelf: An astounding baseline for recognition", "in Proc. IEEE CVPR Workshops", 2014, "https://doi.org/10.1109/CVPRW.2014.131")
    a("J. Donahue et al.", "DeCAF: A deep convolutional activation feature for generic visual recognition", "in Proc. Int. Conf. Machine Learning (ICML)", 2014, "https://arxiv.org/abs/1310.1531")
    a("M. Fernández-Delgado, E. Cernadas, S. Barro, and D. Amorim", "Do we need hundreds of classifiers to solve real world classification problems?", "J. Mach. Learn. Res., vol. 15, pp. 3133–3181", 2014, "https://jmlr.org/papers/v15/delgado14a.html")
    a("S. Ioffe and C. Szegedy", "Batch normalization: Accelerating deep network training by reducing internal covariate shift", "in Proc. ICML", 2015, "https://arxiv.org/abs/1502.03167")
    a("D. P. Kingma and J. Ba", "Adam: A method for stochastic optimization", "in Proc. Int. Conf. Learning Representations (ICLR)", 2015, "https://arxiv.org/abs/1412.6980")
    a("T. Saito and M. Rehmsmeier", "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets", "PLoS ONE, vol. 10, no. 3, e0118432", 2015, "https://doi.org/10.1371/journal.pone.0118432")
    a("K. He, X. Zhang, S. Ren, and J. Sun", "Deep residual learning for image recognition", "in Proc. IEEE CVPR, pp. 770–778", 2016, "https://doi.org/10.1109/CVPR.2016.90")
    a("F. A. Spanhol, L. S. Oliveira, C. Petitjean, and L. Heutte", "A dataset for breast cancer histopathological image classification", "IEEE Trans. Biomed. Eng., vol. 63, no. 7, pp. 1455–1462", 2016, "https://doi.org/10.1109/TBME.2015.2496264")
    a("A. Benavoli, G. Corani, J. Demšar, and M. Zaffalon", "Should we really use post-hoc tests based on mean-ranks?", "J. Mach. Learn. Res., vol. 17, no. 5, pp. 1–10", 2016, "https://jmlr.org/papers/v17/benavoli16a.html")
    a("G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger", "Densely connected convolutional networks", "in Proc. IEEE CVPR", 2017, "https://doi.org/10.1109/CVPR.2017.243")
    a("G. Litjens et al.", "A survey on deep learning in medical image analysis", "Med. Image Anal., vol. 42, pp. 60–88", 2017, "https://doi.org/10.1016/j.media.2017.07.005")
    a("J. A. K. Suykens", "Deep restricted kernel machines using conjugate feature duality", "Neural Comput., vol. 29, no. 8, pp. 2123–2163", 2017, "https://doi.org/10.1162/neco_a_00984")
    a("T. Araújo et al.", "Classification of breast cancer histology images using convolutional neural networks", "PLoS ONE, vol. 12, no. 6, e0177544", 2017, "https://doi.org/10.1371/journal.pone.0177544")
    a("B. Ehteshami Bejnordi et al.", "Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer", "JAMA, vol. 318, no. 22, pp. 2199–2210", 2017, "https://doi.org/10.1001/jama.2017.14585")
    a("A. Rudi and L. Rosasco", "Generalization properties of learning with random features", "in Advances in Neural Information Processing Systems 30", 2017, "https://arxiv.org/abs/1602.04474")
    a("D. Bardou, K. Zhang, and S. M. Ahmad", "Classification of breast cancer based on histology images using convolutional neural networks", "IEEE Access, vol. 6, pp. 24680–24693", 2018, "https://doi.org/10.1109/ACCESS.2018.2831280")
    a("M. Tan and Q. V. Le", "EfficientNet: Rethinking model scaling for convolutional neural networks", "in Proc. ICML", 2019, "https://arxiv.org/abs/1905.11946")
    a("S. Kornblith, J. Shlens, and Q. V. Le", "Do better ImageNet models transfer better?", "in Proc. IEEE CVPR", 2019, "https://doi.org/10.1109/CVPR.2019.00277")
    a("G. Aresta et al.", "BACH: Grand challenge on breast cancer histology images", "Med. Image Anal., vol. 56, pp. 122–139", 2019, "https://doi.org/10.1016/j.media.2019.05.010")
    a("V. Havlíček et al.", "Supervised learning with quantum-enhanced feature spaces", "Nature, vol. 567, pp. 209–212", 2019, "https://doi.org/10.1038/s41586-019-0980-2")
    a("G. Campanella et al.", "Clinical-grade computational pathology using weakly supervised deep learning on whole slide images", "Nat. Med., vol. 25, no. 8, pp. 1301–1309", 2019, "https://doi.org/10.1038/s41591-019-0508-1")
    a("A. Paszke et al.", "PyTorch: An imperative style, high-performance deep learning library", "in Advances in Neural Information Processing Systems 32", 2019, "https://arxiv.org/abs/1912.01703")
    a("A. Mari, T. R. Bromley, J. Izaac, M. Schuld, and N. Killoran", "Transfer learning in hybrid classical-quantum neural networks", "Quantum, vol. 4, art. 340", 2020, "https://doi.org/10.22331/q-2020-10-09-340")
    a("D. Chicco and G. Jurman", "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation", "BMC Genomics, vol. 21, art. 6", 2020, "https://doi.org/10.1186/s12864-019-6413-7")
    a("A. Dosovitskiy et al.", "An image is worth 16x16 words: Transformers for image recognition at scale", "in Proc. ICLR", 2021, "https://arxiv.org/abs/2010.11929")
    a("M. Cerezo et al.", "Variational quantum algorithms", "Nat. Rev. Phys., vol. 3, pp. 625–644", 2021, "https://doi.org/10.1038/s42254-021-00348-9")
    a("M. Y. Lu et al.", "Data-efficient and weakly supervised computational pathology on whole-slide images", "Nat. Biomed. Eng., vol. 5, pp. 555–570", 2021, "https://doi.org/10.1038/s41551-020-00682-w")
    a("C. L. Srinidhi, O. Ciga, and A. L. Martel", "Deep neural network models for computational histopathology: A survey", "Med. Image Anal., vol. 67, art. 101813", 2021, "https://doi.org/10.1016/j.media.2020.101813")
    a("K. Bharti et al.", "Noisy intermediate-scale quantum algorithms", "Rev. Mod. Phys., vol. 94, art. 015004", 2022, "https://doi.org/10.1103/RevModPhys.94.015004")
    a("M. A. Ganaie, M. Hu, A. K. Malik, M. Tanveer, and P. N. Suganthan", "Ensemble deep learning: A review", "Eng. Appl. Artif. Intell., vol. 115, art. 105151", 2022, "https://doi.org/10.1016/j.engappai.2022.105151")
    a("A. K. Malik, R. Gao, M. A. Ganaie, M. Tanveer, and P. N. Suganthan", "Random vector functional link network: Recent developments, applications, and future directions", "Appl. Soft Comput., vol. 143, art. 110377", 2023, "https://doi.org/10.1016/j.asoc.2023.110377")
    a("A. Filiot et al.", "Scaling self-supervised learning for histopathology with masked image modeling", "medRxiv, 2023.07.21.23292757", 2023, "https://doi.org/10.1101/2023.07.21.23292757")
    a("R. J. Chen et al.", "Towards a general-purpose foundation model for computational pathology", "Nat. Med., vol. 30, pp. 850–862", 2024, "https://doi.org/10.1038/s41591-024-02857-3")
    a("E. Vorontsov et al.", "A foundation model for clinical-grade computational pathology and rare cancers detection", "Nat. Med., vol. 30, pp. 2924–2935", 2024, "https://doi.org/10.1038/s41591-024-03141-0")
    a("M. Oquab et al.", "DINOv2: Learning robust visual features without supervision", "Trans. Mach. Learn. Res.", 2024, "https://arxiv.org/abs/2304.07193")
    a("A. Filiot, P. Jacob, A. Mac Kain, and C. Saillard", "Phikon-v2, a large and public feature extractor for biomarker prediction", "arXiv:2409.09173", 2024, "https://arxiv.org/abs/2409.09173")
    a("M. Tanveer, T. Rajani, R. Rastogi, Y.-H. Shao, and M. A. Ganaie", "Comprehensive review on twin support vector machines", "Ann. Oper. Res., vol. 339, no. 3, pp. 1223–1268", 2024, "https://doi.org/10.1007/s10479-022-04575-w")
    a("D. Guha, S. Kuiry, S. Mitra, S. Bhattacharyya, and N. Das", "ResQ: A hybrid classical-quantum model for efficient breast cancer image classification", "Appl. Soft Comput., vol. 183, art. 113631", 2025, "https://doi.org/10.1016/j.asoc.2025.113631")
    a("A. Quadir and M. Tanveer", "Randomized based restricted kernel machine for hyperspectral image classification", "arXiv:2503.05837", 2025, "https://arxiv.org/abs/2503.05837")
    return R

NEW = [
 ("K. Simonyan and A. Zisserman", "Very deep convolutional networks for large-scale image recognition", "arXiv:1409.1556", 2014, "https://arxiv.org/abs/1409.1556"),
 ("P. Rebentrost, M. Mohseni, and S. Lloyd", "Quantum support vector machine for big data classification", "Phys. Rev. Lett., vol. 113, art. 130503", 2014, "https://arxiv.org/abs/1307.0471"),
 ("C. Szegedy et al.", "Going deeper with convolutions", "in Proc. IEEE CVPR", 2015, "https://doi.org/10.1109/CVPR.2015.7298594"),
 ("Y. LeCun, Y. Bengio, and G. Hinton", "Deep learning", "Nature, vol. 521, pp. 436–444", 2015, "https://doi.org/10.1038/nature14539"),
 ("O. Russakovsky et al.", "ImageNet large scale visual recognition challenge", "Int. J. Comput. Vis., vol. 115, pp. 211–252", 2015, "https://doi.org/10.1007/s11263-015-0816-y"),
 ("A. Kandala et al.", "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets", "Nature, vol. 549, pp. 242–246", 2017, "https://doi.org/10.1038/nature23879"),
 ("J. Biamonte, P. Wittek, N. Pancotti, P. Rebentrost, N. Wiebe, and S. Lloyd", "Quantum machine learning", "Nature, vol. 549, pp. 195–202", 2017, "https://doi.org/10.1038/nature23474"),
 ("J. Preskill", "Quantum computing in the NISQ era and beyond", "Quantum, vol. 2, art. 79", 2018, "https://doi.org/10.22331/q-2018-08-06-79"),
 ("J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, and H. Neven", "Barren plateaus in quantum neural network training landscapes", "Nat. Commun., vol. 9, art. 4812", 2018, "https://doi.org/10.1038/s41467-018-07090-4"),
 ("K. Mitarai, M. Negoro, M. Kitagawa, and K. Fujii", "Quantum circuit learning", "Phys. Rev. A, vol. 98, art. 032309", 2018, "https://doi.org/10.1103/PhysRevA.98.032309"),
 ("M. Schuld, V. Bergholm, C. Gogolin, J. Izaac, and N. Killoran", "Evaluating analytic gradients on quantum hardware", "Phys. Rev. A, vol. 99, art. 032331", 2019, "https://doi.org/10.1103/PhysRevA.99.032331"),
 ("M. Benedetti, E. Lloyd, S. Sack, and M. Fiorentini", "Parameterized quantum circuits as machine learning models", "Quantum Sci. Technol., vol. 4, art. 043001", 2019, "https://arxiv.org/abs/1906.07682"),
 ("M. Talo", "Automated classification of histopathology images using transfer learning", "Artif. Intell. Med., vol. 101, art. 101743", 2019, "https://arxiv.org/abs/1903.10035"),
 ("S. U. Khan, N. Islam, Z. Jan, I. Ud Din, and J. J. P. C. Rodrigues", "A novel deep learning based framework for the detection and classification of breast cancer using transfer learning", "Pattern Recognit. Lett., vol. 125, pp. 1–6", 2019, "https://doi.org/10.1016/j.patrec.2019.03.022"),
 ("M. Schuld, A. Bocharov, K. M. Svore, and N. Wiebe", "Circuit-centric quantum classifiers", "Phys. Rev. A, vol. 101, art. 032308", 2020, "https://arxiv.org/abs/1804.00633"),
 ("M. Henderson, S. Shakya, S. Pradhan, and T. Cook", "Quanvolutional neural networks: Powering image recognition with quantum circuits", "Quantum Mach. Intell., vol. 2, art. 2", 2020, "https://doi.org/10.1007/s42484-020-00012-y"),
 ("V. Azevedo, C. Silva, and I. Dutra", "Quantum transfer learning for breast cancer detection", "Quantum Mach. Intell., vol. 4, art. 5", 2022, "https://doi.org/10.1007/s42484-022-00062-4"),
 ("S. Chattopadhyay, A. Dey, P. K. Singh, D. Oliva, E. Cuevas, and R. Sarkar", "MTRRE-Net: A deep learning model for detection of breast cancer from histopathological images", "Comput. Biol. Med., vol. 150, art. 106155", 2022, "https://doi.org/10.1016/j.compbiomed.2022.106155"),
 ("S. Chattopadhyay, A. Dey, P. K. Singh, and R. Sarkar", "DRDA-Net: Dense residual dual-shuffle attention network for breast cancer classification using histopathological images", "Comput. Biol. Med., vol. 145, art. 105437", 2022, "https://doi.org/10.1016/j.compbiomed.2022.105437"),
 ("S. Dey, S. Mitra, S. Chakraborty, D. Mondal, M. Nasipuri, and N. Das", "GC-EnC: A copula based ensemble of CNNs for malignancy identification in breast histopathology and cytology images", "Comput. Biol. Med., vol. 152, art. 106329", 2023, "https://pubmed.ncbi.nlm.nih.gov/36473342/"),
 ("R. Majumdar, B. Baral, B. Bhalgamiya, and T. D. Roy", "Histopathological cancer detection using hybrid quantum computing", "arXiv:2302.04633", 2023, "https://arxiv.org/abs/2302.04633"),
 ("B. Kolla and P. Venugopal", "An integrated approach for magnification independent breast cancer classification", "Biomed. Signal Process. Control, vol. 88, art. 105594", 2024, "https://doi.org/10.1016/j.bspc.2023.105594"),
 ("D. Guha, S. Mitra, S. Kuiry, and N. Das", "An ensemble framework approach of hybrid quantum convolutional neural networks for classification of breast cancer images", "arXiv:2409.15958", 2024, "https://arxiv.org/abs/2409.15958"),
 ("J. Bowles, S. Ahmed, and M. Schuld", "Better than classical? The subtle art of benchmarking quantum machine learning models", "arXiv:2403.07059", 2024, "https://arxiv.org/abs/2403.07059"),
]
PREV_COUNT = 64

NEW2 = [
 ("S. Deniz, A. Şengür, Z. Kadiroğlu, Y. Guo, V. Bajaj, and Ü. Budak", "Transfer learning based histopathologic image classification for breast cancer detection", "Health Inf. Sci. Syst., vol. 6, art. 18", 2018, "https://doi.org/10.1007/s13755-018-0057-x"),
 ("F. Tacchino, C. Macchiavello, D. Gerace, and D. Bajoni", "An artificial neuron implemented on an actual quantum processor", "npj Quantum Inf., vol. 5, art. 26", 2019, "https://arxiv.org/abs/1811.02266"),
 ("S. Sim, P. D. Johnson, and A. Aspuru-Guzik", "Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms", "Adv. Quantum Technol., vol. 2, art. 1900070", 2019, "https://arxiv.org/abs/1905.10876"),
 ("Ü. Budak, Z. Cömert, Z. N. Rashid, A. Şengür, and M. Çıbuk", "Computer-aided diagnosis system combining FCN and Bi-LSTM model for efficient breast cancer detection from histopathological images", "Appl. Soft Comput., vol. 85, art. 105765", 2019, "https://doi.org/10.1016/j.asoc.2019.105765"),
 ("A. Kumar et al.", "Deep feature learning for histopathological image classification of canine mammary tumors and human breast cancer", "Inf. Sci., vol. 508, pp. 405–421", 2020, "https://doi.org/10.1016/j.ins.2019.08.072"),
 ("J. Liu et al.", "Hybrid quantum-classical convolutional neural networks", "Sci. China Phys. Mech. Astron., vol. 64, art. 290311", 2021, "https://doi.org/10.1007/s11433-021-1734-3"),
 ("A. Skolik, J. R. McClean, M. Mohseni, P. van der Smagt, and M. Leib", "Layerwise learning for quantum neural networks", "Quantum Mach. Intell., vol. 3, art. 5", 2021, "https://arxiv.org/abs/2006.14904"),
]
OLD = refs()
assert len(OLD) == 40
REFS_PREV = sorted(OLD + NEW, key=lambda r: r[3])
REFS_V2 = sorted(REFS_PREV + NEW2, key=lambda r: r[3])
REM = {1,2,3,4,5,6}
NEW3 = [('N. Bussola, A. Marcolini, V. Maggio, G. Jurman, and C. Furlanello', 'AI slipping on tiles: Data leakage in digital pathology', 'arXiv:1909.06539', 2019, 'https://arxiv.org/abs/1909.06539'), ('M. Raghu, C. Zhang, J. Kleinberg, and S. Bengio', 'Transfusion: Understanding transfer learning for medical imaging', 'in Advances in Neural Information Processing Systems 32', 2019, 'https://arxiv.org/abs/1902.07208'), ('C. L. Torre, F. Bray, R. L. Siegel, J. Ferlay, J. Lortet-Tieulent, and A. Jemal', 'Global cancer statistics, 2012', 'CA Cancer J. Clin., vol. 65, no. 2, pp. 87–108', 2015, 'https://doi.org/10.3322/caac.21262'), ('C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna', 'Rethinking the Inception architecture for computer vision', 'in Proc. IEEE CVPR', 2016, 'https://doi.org/10.1109/CVPR.2016.308'), ('A. Vaswani et al.', 'Attention is all you need', 'in Advances in Neural Information Processing Systems 30', 2017, 'https://arxiv.org/abs/1706.03762'), ('Z. Liu et al.', 'Swin Transformer: Hierarchical vision transformer using shifted windows', 'in Proc. IEEE/CVF ICCV', 2021, 'https://doi.org/10.1109/ICCV48922.2021.00986'), ('M. Caron et al.', 'Emerging properties in self-supervised vision transformers', 'in Proc. IEEE/CVF ICCV', 2021, 'https://arxiv.org/abs/2104.14294'), ('H. Sung et al.', 'Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries', 'CA Cancer J. Clin., vol. 71, no. 3, pp. 209–249', 2021, 'https://doi.org/10.3322/caac.21660'), ('Q. Shi, R. Katuwal, P. N. Suganthan, and M. Tanveer', 'Random vector functional link neural network based ensemble deep learning', 'Pattern Recognit., vol. 117, art. 107978', 2021, 'https://doi.org/10.1016/j.patcog.2021.107978'), ('K. He, X. Chen, S. Xie, Y. Li, P. Dollár, and R. Girshick', 'Masked autoencoders are scalable vision learners', 'in Proc. IEEE/CVF CVPR', 2022, 'https://arxiv.org/abs/2111.06377'), ('Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie', 'A ConvNet for the 2020s', 'in Proc. IEEE/CVF CVPR', 2022, 'https://doi.org/10.1109/CVPR52688.2022.01167'), ('A. Ray, D. Madan, S. Patil, M. A. Rapsomaniki, and P. Pati', 'Hybrid quantum-classical graph neural networks for tumor classification in digital pathology', 'arXiv:2310.11353', 2023, 'https://arxiv.org/abs/2310.11353'), ('A. Quadir, M. Sajid, and M. Tanveer', 'One class restricted kernel machines', 'arXiv:2502.10443', 2025, 'https://arxiv.org/abs/2502.10443'), ('R. Mishra, M. Akhtar, and M. Tanveer', 'CI-RKM: A class-informed approach to robust restricted kernel machines', 'arXiv:2504.11476', 2025, 'https://arxiv.org/abs/2504.11476'), ('A. Quadir, M. Sajid, M. Akhtar, and M. Tanveer', 'Twin restricted kernel machines for multiview classification', 'arXiv:2512.15757', 2025, 'https://arxiv.org/abs/2512.15757'), ('P. Marza et al.', 'THUNDER: Tile-level histopathology image understanding benchmark', 'arXiv:2507.07860', 2025, 'https://arxiv.org/abs/2507.07860'), ('G. Campanella et al.', 'A clinical benchmark of public self-supervised pathology foundation models', 'Nat. Commun., vol. 16, art. 3640', 2025, 'https://doi.org/10.1038/s41467-025-58796-1'), ('M. Alber et al.', 'Atlas: A novel pathology foundation model by Mayo Clinic, Charité, and Aignostics', 'arXiv:2501.05409', 2025, 'https://arxiv.org/abs/2501.05409'), ('E. Yurtseven', 'Parallel multi-circuit quantum feature fusion in hybrid quantum-classical convolutional neural networks for breast tumor classification', 'arXiv:2512.02066', 2025, 'https://arxiv.org/abs/2512.02066'), ('L. Stanescu and C. Stoica-Spahiu', 'Clinically oriented evaluation of transfer learning strategies for cross-site breast cancer histopathology classification', 'Appl. Sci., vol. 15, no. 23, art. 12819', 2025, 'https://doi.org/10.3390/app152312819'), ('Y. R. Sobrinho, J. R. R. Manesco, and J. P. Papa', 'On the complementarity of quantum and classical features: Adaptive hybrid quantum-classical feature fusion for breast cancer classification', 'arXiv:2604.22903', 2026, 'https://arxiv.org/abs/2604.22903'), ('I. Ezuma and O. Medaiyese', 'Magnification-invariant image classification via domain generalization and stable sparse embedding signatures', 'arXiv:2604.25817', 2026, 'https://arxiv.org/abs/2604.25817')]
REFS = sorted([r for i, r in enumerate(REFS_V2, 1) if i not in REM] + NEW3, key=lambda r: r[3])
assert min(r[3] for r in REFS) >= 2015
assert [r[3] for r in REFS] == sorted(r[3] for r in REFS)

import json as _j
_perm = {int(k): v for k, v in _j.load(open('refperm.json')).items()}
REFS = [REFS[old - 1] for old, new in sorted(_perm.items(), key=lambda kv: kv[1])]
