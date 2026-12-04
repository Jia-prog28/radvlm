# Data Card

| Dataset | Source | Licence | Downloaded | Size | Notes |
| --- | --- | --- | --- | --- | --- |
| IU X-Ray (Open-I) | kaggle.com/datasets/raddar/chest-xrays-indiana-university | CC BY-NC-ND 4.0 (non-commercial, no derivatives). Academic use only; confirm with supervisor. | Dec 2026, CSV files only (images, 13.2 GB, are used inside Kaggle) | 3,794 frontal images, 3,666 studies | Reports cleaned (XXXX removed); 487 reports have no Findings |
| NIH ChestX-ray14 | kaggle.com/datasets/nih-chest-xrays/data | CC0-1.0 | Dec 2026, labels CSV only | 112,120 images, 30,805 patients | 14 labels; 53.7% No Finding in train; Hernia 0.20% |

## Splits
Patient/study-level (no group in two splits), seed 42, 70/10/20. Not committed to Git; recreate with scripts/prepare_iu.py and scripts/prepare_nih.py.
- IU X-Ray: 2,656 / 378 / 760 images (train/val/test)
- NIH: 78,873 / 10,953 / 22,294 images (train/val/test)
