"""NIH ChestX-ray14 label parsing."""
import pandas as pd

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]

def load_nih(labels_csv: str) -> pd.DataFrame:
    """One row per image with 14 multi-hot label columns ('No Finding' = all zeros)."""
    df = pd.read_csv(labels_csv).rename(columns={"Image Index": "image", "Finding Labels": "finding_labels",
                                                 "Patient ID": "patient_id", "View Position": "view"})
    for lab in LABELS:
        df[lab] = df["finding_labels"].apply(lambda s, lab=lab: int(lab in s.split("|")))
    return df
