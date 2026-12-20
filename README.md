# Final Breast Paper, Lung Study Preserved

The authoritative version of this project is the editable paper in [`deliverables/final_paper.docx`](deliverables/final_paper.docx). Its tables and reported values are final. The figure gallery is synced from that document.

## Final paper

- [Download the editable Word paper](deliverables/final_paper.docx)
- [Browse the 18 final figures](figures/final/README.md)

The PDF export could not be refreshed in this workspace because LibreOffice is unavailable and Word automation is blocked. Use the DOCX as the current paper; `deliverables/final_paper.pdf` is an older export.

## Final figures

![Figure 1](figures/final/figure-01.png)

![Figure 2](figures/final/figure-02.png)

![Figure 3](figures/final/figure-03.png)

![Figure 4](figures/final/figure-04.png)

![Figure 5](figures/final/figure-05.png)

![Figure 6](figures/final/figure-06.png)

![Figure 7](figures/final/figure-07.png)

![Figure 8](figures/final/figure-08.png)

![Figure 9](figures/final/figure-09.png)

![Figure 10](figures/final/figure-10.png)

![Figure 11](figures/final/figure-11.png)

![Figure 12](figures/final/figure-12.png)

![Figure 13](figures/final/figure-13.png)

![Figure 14](figures/final/figure-14.png)

![Figure 15](figures/final/figure-15.png)

![Figure 16](figures/final/figure-16.png)

![Figure 17](figures/final/figure-17.png)

![Figure 18](figures/final/figure-18.png)

## Rebuild and synchronize the final paper

The editable Word paper is the source of truth. On Windows run:

```powershell
.\run_all.ps1
```

On Git Bash or Linux/macOS, use `./run_all.sh`.

The build copies the exact figures embedded in the final DOCX into the figure gallery and updates the caption index. It does not edit table contents, add ranks, reorder results or rerun experiments. PDF export requires an available Word or LibreOffice renderer.

To only export the figures already embedded in the document, run `python sync_final_paper.py`.
## Lung study

## Final Lung paper and reruns

- [Download the final Lung paper](deliverables/lung_final_paper.docx).
- `./run_lung_all.sh` and `./run_lung_post.sh` refresh only the saved Lung tables and figures; they do not rerun training.
- The direct experiment runner `python src/run_lung.py` has no SVM models in its registry and ignores an old explicit SVM model name. Direct experimental reruns can produce new metrics; use the saved paper outputs when you need the exact published values.

Breast files and the breast paper above remain separate.
