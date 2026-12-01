### T1_datasets: Dataset summary

| dataset | modality | task | images | patients | split | status |
|---|---|---|---|---|---|---|
| Bioimaging2015 (BI) | H&E histology 200x | benign vs malignant | 285 (124+18 B, 125+18 M) | n/a (no IDs) | given 249/36; 5x2 CV on 285 | run |
| BreakHis (40X/100X/200X/400X) | H&E histology | benign vs malignant | 7,909 (2,480 B / 5,429 M; 40X 1,995, 100X 2,081, 200X 2,013, 400X 1,820) | 82 (24 benign, 58 malignant) | patient-wise 60/20/20 % of patients, 5 seeds (split 0: 49/16/17 patients); image-level random 3:1:1 as a separate protocol | run |
| Lung (CT + histopathology, 4 sources combined) | CT / histopathology | non-cancerous vs cancerous | [PENDING: dataset not run] | [PENDING: dataset not run] | notebook 35/35/30 (decided) | paused: required two-class Kaggle data not available |

**Takeaway:** BI and BreakHis were run; the Lung dataset was not (the supplied 1,000-image 4-class CT set is a different dataset).

*Notes:* BreakHis counts are from the files on disk; the patient-wise split is ours and differs from the ResQ authors' split.
