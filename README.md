# RadVLM
Explainable chest X-ray analysis and report generation with vision-language models (KFUEIT FYP).
Roadmap: see the "RadVLM – Implementation Roadmap" document. Research prototype only, not for clinical use.

## Quick start (Week 0)
```bash
git init && git add . && git commit -m "Project skeleton"
pip install -r requirements.txt
python scripts/check_gpu.py            # GPU check
python -m pytest -q                    # tests should pass
python scripts/download_data.py iu     # needs ~/.kaggle/kaggle.json
python scripts/prepare_iu.py           # cleans reports, writes data/splits/iu_{train,val,test}.csv
```
**Colab/Kaggle tip:** clone the repo, `pip install -r requirements.txt`, and save checkpoints to Google Drive every epoch.
For NIH ChestX-ray14, attach the dataset in a Kaggle notebook instead of downloading it (very large). Use `nih-sample` to test pipelines.

## Layout
`src/radvlm/` code · `scripts/` entry points · `configs/` settings · `data/` (git-ignored) · `docs/` data card and logs · `results/` tables and figures.

## Week 1 checklist
- [ ] Skeleton on GitHub  - [ ] GPU verified  - [ ] IU X-Ray downloaded, licence recorded in docs/data_card.md
- [ ] prepare_iu.py runs on real data  - [ ] EDA notebook: class counts, image sizes, report lengths
