### TL5_Lung_duplicates: Lung: exact (md5) and near (16x16 average hash, Hamming <= 8) duplicates between test and train+validation images

| item | seed | n_test | exact_dup_test_images | near_dup_test_images | near_dup_pct | nearest_label_conflicts |
|---|---|---|---|---|---|---|
| dataset: 17461 images, 16458 unique files; 1882 images in 879 exact-duplicate groups; groups spanning both classes: 0 |  |  |  |  |  |  |
| test vs train+validation | 42 | 5239 | 426 | 743 | 14.18 | 0 |
| test vs train+validation | 70 | 5239 | 408 | 707 | 13.49 | 0 |
| test vs train+validation | 165 | 5239 | 411 | 730 | 13.93 | 0 |

**Takeaway:** A sizeable share of test images has a byte-identical or near-identical, same-label copy in train+validation; the dataset has no patient identifiers, so the split cannot be made patient-wise.

*Notes:* Hash rule identical to the BreakHis check. 'nearest_label_conflicts' = near-duplicate test images whose nearest train/val image has the other label.
