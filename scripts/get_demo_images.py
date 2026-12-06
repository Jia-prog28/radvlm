"""Download a few IU X-Ray test images (with their real reports) for the demo.
Usage: python scripts/get_demo_images.py"""
import os, subprocess
import pandas as pd

df = pd.read_csv("data/splits/iu_test.csv")
low = df["impression"].fillna("").str.lower()
normal = low.str.contains("no acute|normal|no active")
pick = pd.concat([df[~normal].sample(3, random_state=1), df[normal].sample(3, random_state=1)])
os.makedirs("demo_images", exist_ok=True)
for fn in pick["filename"]:
    subprocess.run(["kaggle", "datasets", "download", "-d", "raddar/chest-xrays-indiana-university",
                    "-f", f"images/images_normalized/{fn}", "-p", "demo_images", "--unzip"], check=False)
pick[["filename", "report"]].to_csv("demo_images/reports.csv", index=False)
print("\nFiles in demo_images:", sorted(os.listdir("demo_images")))
