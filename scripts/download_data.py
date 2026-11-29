"""Download datasets with the Kaggle CLI (needs ~/.kaggle/kaggle.json).
Usage: python scripts/download_data.py iu | nih-sample | nih-full
NOTE: nih-full is very large (tens of GB). On Colab/Kaggle prefer attaching it as a notebook dataset."""
import subprocess, sys
DS = {"iu": ("raddar/chest-xrays-indiana-university", "data/raw/iu_xray"),
      "nih-sample": ("nih-chest-xrays/sample", "data/raw/nih_sample"),
      "nih-full": ("nih-chest-xrays/data", "data/raw/nih")}
if len(sys.argv) != 2 or sys.argv[1] not in DS:
    sys.exit(__doc__)
slug, out = DS[sys.argv[1]]
subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", out, "--unzip"], check=True)
print("Done ->", out, "\nRead the dataset page for its licence and terms, then record them in docs/data_card.md")
