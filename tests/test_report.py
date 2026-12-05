import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.report.template import build_report

def test_flags_and_text():
    r = build_report({"Effusion": 0.9, "Mass": 0.2, "Pleural_Thickening": 0.6}, threshold=0.5)
    assert r["flagged"] == ["Effusion", "Pleural_Thickening"]
    assert "effusion (90%)" in r["findings"] and "pleural thickening" in r["impression"]

def test_nothing_flagged():
    r = build_report({"Effusion": 0.1}, threshold=0.5)
    assert r["flagged"] == [] and "No finding" in r["findings"]
