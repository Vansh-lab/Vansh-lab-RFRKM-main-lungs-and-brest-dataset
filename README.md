# Final Breast Paper, Lung Study Preserved

The authoritative version of this project is the editable paper in [`deliverables/final_paper.docx`](deliverables/final_paper.docx). Its tables and reported values are final. The PDF and figure gallery below are exported from that document.

## Final paper

- [Read or download the final paper PDF](deliverables/final_paper.pdf)
- [Download the editable Word paper](deliverables/final_paper.docx)
- [Browse the 18 final figures](figures/final/README.md)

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

## Synchronize the final paper figures

When the source Word paper is updated, replace `deliverables/final_paper.docx`, then run:

```bash
python sync_final_paper.py
```

On Windows, `.\run_all.ps1` runs the same sync. On Git Bash or Linux/macOS, use `./run_all.sh`.

This exports the images embedded in the final document to `figures/final/` and updates their caption index. To create the PDF as well, install LibreOffice and run:

```bash
python sync_final_paper.py --pdf
```

The repository's `run_all.sh` and Windows `run_all.ps1` sync the final breast DOCX, PDF and figures.

## Lung study

The existing Lung dataset, code, result tables and figures remain in the repository. Run `run_lung_all.sh` to execute the Lung experiments and `run_lung_post.sh` to regenerate the Lung tables and `figures/FL1`–`FL3`. The earlier combined paper build and its report are preserved for this study; the breast paper above is the current final breast version.

The breast model implementations in `src/` match the model families named in the final paper. The Lung workflow remains available through its separate scripts.
