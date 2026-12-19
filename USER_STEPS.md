# Use the final paper

The Lung study and its existing scripts/results remain in the repository. Use `run_lung_all.sh` and `run_lung_post.sh` for that workflow; the steps below apply to the final breast paper.

1. Open `deliverables/final_paper.pdf` to view the final paper and its tables.
2. Open `figures/final/README.md` to browse the 18 figures individually.
3. To re-export the figures after changing the Word source, replace `deliverables/final_paper.docx` and run:

   ```bash
   python sync_final_paper.py --pdf
   ```

The root `README.md` links to the editable paper, PDF and figure gallery.
