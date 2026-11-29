import os, sys, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.data.iu_xray import clean_text, load_iu
from radvlm.data.splits import make_splits

def test_clean_text():
    assert clean_text("The heart is XXXX normal .") == "The heart is normal."
    assert clean_text(float("nan")) == ""

def test_load_and_split(tmp_path):
    rep = pd.DataFrame({"uid": range(1, 41), "findings": ["Lungs clear. XXXX"] * 39 + [None],
                        "impression": ["No acute disease."] * 40})
    proj = pd.DataFrame({"uid": [u for u in range(1, 41) for _ in (0, 1)],
                         "filename": [f"{u}_{k}.png" for u in range(1, 41) for k in (0, 1)],
                         "projection": ["Frontal", "Lateral"] * 40})
    rep.to_csv(tmp_path / "r.csv", index=False); proj.to_csv(tmp_path / "p.csv", index=False)
    df = load_iu(str(tmp_path / "r.csv"), str(tmp_path / "p.csv"))
    assert len(df) == 40 and (df.projection == "Frontal").all()
    parts = make_splits(df, "uid", seed=1)
    assert sum(len(p) for p in parts.values()) == len(df)
