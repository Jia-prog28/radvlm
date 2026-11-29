"""Load and clean the IU X-Ray (Open-I) reports."""
import re
import pandas as pd

_PLACEHOLDER = re.compile(r"\bX{2,}\b")  # anonymisation tokens such as XXXX

def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    text = _PLACEHOLDER.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([.,;:])", r"\1", text)

def load_iu(reports_csv: str, projections_csv: str, frontal_only: bool = True) -> pd.DataFrame:
    """One row per image: uid, filename, projection, findings, impression, report."""
    rep = pd.read_csv(reports_csv); proj = pd.read_csv(projections_csv)
    rep.columns = [c.lower() for c in rep.columns]; proj.columns = [c.lower() for c in proj.columns]
    for col in ("findings", "impression"):
        rep[col] = rep[col].map(clean_text)
    rep = rep[(rep["findings"] != "") | (rep["impression"] != "")]
    df = proj.merge(rep[["uid", "findings", "impression"]], on="uid", how="inner")
    if frontal_only:
        df = df[df["projection"].str.lower() == "frontal"]
    df["report"] = df.apply(
        lambda r: " ".join(p for p in (f"Findings: {r.findings}" if r.findings else "",
                                       f"Impression: {r.impression}" if r.impression else "") if p), axis=1)
    return df.reset_index(drop=True)
