# Final-paper repository

`deliverables/final_paper.docx` is the source of truth for the published results. `deliverables/final_paper.pdf` is the matching PDF export. The 18 figure files in `figures/final/` are extracted directly from the DOCX.

Run `python sync_final_paper.py --pdf` to synchronize the figures and PDF. The root `run_all.sh` is the same final-paper sync entry point. No training or table-generation job runs by default; the final tables and result values are kept in the paper itself.

The retained classifier implementations in `src/baselines.py` match the final paper's search-space table: RFRKM, RFRKM-scaled, SVM-RBF, SVM-linear, logistic regression, ridge, random forest, KNN and RVFL. The paper also names the ResQ-50 and classical ResNet-50 comparison models.
