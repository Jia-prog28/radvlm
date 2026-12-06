import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.consistency.checker import check_report, extract_findings

def st(text):
    return {k: v["status"] for k, v in extract_findings(text).items()}

def test_negation_list():
    s = st("No pleural effusion or pneumothorax. Heart size is normal.")
    assert s["Effusion"] == "absent" and s["Pneumothorax"] == "absent" and s["Cardiomegaly"] == "absent"

def test_present_and_scope():
    s = st("Mild cardiomegaly. No evidence of pneumonia but there is a nodule.")
    assert s["Cardiomegaly"] == "present" and s["Pneumonia"] == "absent" and s["Nodule"] == "present"

def test_uncertain_and_no_change():
    s = st("Possible infiltrate at the left base. No change in cardiomegaly.")
    assert s["Infiltration"] == "uncertain" and s["Cardiomegaly"] == "present"

def test_clear_lungs():
    s = st("The lungs are clear.")
    assert s["Edema"] == s["Pneumonia"] == s["Consolidation"] == s["Infiltration"] == "absent"

def test_contradictions():
    r = check_report("No pleural effusion. Small nodule.", {"Effusion": 0.9, "Nodule": 0.1, "Mass": 0.8}, threshold=0.5)
    sev = {(f["finding"], f["severity"]) for f in r["flags"]}
    assert ("Effusion", "contradiction") in sev and ("Nodule", "contradiction") in sev and ("Mass", "info") in sev

def test_agreement():
    r = check_report("No pleural effusion.", {"Effusion": 0.1}, threshold=0.5)
    assert r["flags"] == [] and r["table"][0]["agrees"] is True

def test_pericardial_and_question():
    s = st("Question pericardial effusion. Question pleural effusion on the left.")
    assert s["Effusion"] == "uncertain"
    assert "Effusion" not in st("Large pericardial effusion.")
