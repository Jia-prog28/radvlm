"""Consistency checker: compare the findings a report states with the detector's output.
Rule-based extractor (negation and uncertainty aware) + comparison logic. No GPU needed."""
import re

SYNONYMS = {
    "Atelectasis": ["atelectasis", "atelectatic", "volume loss"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement", "heart is enlarged", "heart size is enlarged",
                     "cardiac silhouette is enlarged", "enlarged cardiac silhouette"],
    "Effusion": ["pleural effusion", "effusion"],
    "Infiltration": ["infiltrate", "infiltration"],
    "Mass": ["mass", "masses"],
    "Nodule": ["nodule", "nodular"],
    "Pneumonia": ["pneumonia", "pneumonitis"],
    "Pneumothorax": ["pneumothorax", "pneumothoraces"],
    "Consolidation": ["consolidation", "consolidative", "airspace disease", "airspace opacity"],
    "Edema": ["edema", "pulmonary edema"],
    "Emphysema": ["emphysema", "emphysematous"],
    "Fibrosis": ["fibrosis", "fibrotic"],
    "Pleural_Thickening": ["pleural thickening", "thickened pleura", "pleural scarring"],
    "Hernia": ["hernia"],
}
_PATTERNS = {lab: re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, t), key=len, reverse=True)) + r")s?\b")
             for lab, t in SYNONYMS.items()}
_PATTERNS["Effusion"] = re.compile(r"\b(?<!pericardial )(?:pleural effusion|effusion)s?\b")  # not pericardial
_NEG = re.compile(r"\b(?:no|without|negative for|free of|absence of|absent|not|resolved|clear of|ruled? out)\b")
_UNC = re.compile(r"\b(?:possible|possibly|probable|probably|may|might|could|cannot exclude|can not exclude|suspicious|"
                  r"question(?:able)?|likely|versus|vs|suggests?|suggestive|concern for|equivocal)\b|\?")
_END = re.compile(r"\b(?:but|however|although|though|except|otherwise)\b|[;:]")
_NO_CHANGE = re.compile(r"\bno (?:significant |interval |appreciable )?change\b")
_NORMAL_HEART = re.compile(r"\b(?:heart size|cardiac silhouette|cardiomediastinal silhouette|heart)\b[^.]*\b(?:normal|unremarkable)\b")
_CLEAR_LUNGS = re.compile(r"\blungs?\b[^.]{0,30}\bclear\b|\bclear lungs?\b")
_CLEAR_LABELS = ["Consolidation", "Infiltration", "Pneumonia", "Edema"]

def _name(label: str) -> str:
    return label.replace("_", " ").lower()

def _status(sentence: str, start: int) -> str:
    before = sentence[:start]
    ends = [m.end() for m in _END.finditer(before)]
    seg = before[ends[-1]:] if ends else before
    if _NEG.search(seg):
        return "absent"
    return "uncertain" if _UNC.search(seg) else "present"

def extract_findings(text: str) -> dict:
    """Return {label: {"status": present|absent|uncertain, "evidence": sentence}} for the 14 findings."""
    found = {}
    def add(label, status, sent):
        old = found.get(label)
        rank = {"present": 3, "uncertain": 2, "absent": 1}
        if old is None or rank[status] > rank[old["status"]]:
            found[label] = {"status": status, "evidence": sent.strip()}
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text.lower()):
        s = _NO_CHANGE.sub("stable", sent)
        for lab, pat in _PATTERNS.items():
            for m in pat.finditer(s):
                add(lab, _status(s, m.start()), sent)
        if _NORMAL_HEART.search(s):
            add("Cardiomegaly", "absent", sent)
        if _CLEAR_LUNGS.search(s):
            for lab in _CLEAR_LABELS:
                add(lab, "absent", sent)
    return found

def check_report(text: str, probs: dict, threshold: float = 0.5, margin: float = 0.1) -> dict:
    """Compare report statements with detector probabilities. Returns {"flags": [...], "table": [...]}."""
    stated, hi, lo = extract_findings(text), threshold + margin, threshold - margin
    flags, table = [], []
    for lab, info in stated.items():
        p = probs.get(lab)
        if p is None:
            continue
        agrees = None
        if info["status"] == "absent":
            agrees = p < hi
            if not agrees:
                flags.append({"finding": lab, "severity": "contradiction",
                              "message": f"Report says no {_name(lab)}, but the detector probability is {p:.2f} (above {hi:.2f})."})
        elif info["status"] == "present":
            agrees = p > lo
            if not agrees:
                flags.append({"finding": lab, "severity": "contradiction",
                              "message": f"Report mentions {_name(lab)}, but the detector probability is only {p:.2f} (below {lo:.2f})."})
        table.append({"finding": lab, "report says": info["status"], "detector probability": round(p, 2),
                      "agrees": agrees, "evidence": info["evidence"]})
    for lab, p in probs.items():
        if lab not in stated and p >= hi:
            flags.append({"finding": lab, "severity": "info",
                          "message": f"Detector suggests {_name(lab)} ({p:.2f}) but the report does not mention it."})
    return {"flags": flags, "table": table}

