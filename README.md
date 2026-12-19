# Rice (Cammeo vs. Osmancik) binary classification: mini-project

| File | What it is |
|---|---|
| `rice_classification.ipynb` | **Deliverable 1.** The full analysis, executed, with all plots inline. Runs top-to-bottom after a kernel restart in about one minute. |
| `report.pdf` | **Deliverable 2.** Technical report (4.4 pages of text and tables, plus a figure appendix). |
| `requirements.txt` | **Deliverable 3.** Pinned package versions (Python 3.12.10). |
| `data/Rice_Cammeo_Osmancik.arff` | UCI dataset 545. The notebook downloads it automatically if it is missing. |
| `figures/`, `results/` | Figures and tables written by the notebook. |
| `build_notebook.py`, `build_report.py` | Scripts that generate the notebook and the report. The PDF is built from `results/`, so its numbers always match the notebook. |

## Reproduce
```bash
python -m venv .venv && .venv/Scripts/activate      # or: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace rice_classification.ipynb
python build_report.py
```
