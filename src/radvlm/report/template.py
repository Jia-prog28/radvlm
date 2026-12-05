"""Template-based preliminary report from detector output.
Interim fallback until the vision-language report generator is trained. Not a diagnosis."""

def _name(label: str) -> str:
    return label.replace("_", " ").lower()

def build_report(probs: dict, threshold: float = 0.5, top_k: int = 4) -> dict:
    hits = sorted(((l, p) for l, p in probs.items() if p >= threshold), key=lambda t: -t[1])[:top_k]
    if hits:
        parts = ", ".join(f"{_name(l)} ({p:.0%})" for l, p in hits)
        findings = f"The model flags possible findings: {parts}."
        impression = ("Preliminary AI-assisted result suggests possible " + ", ".join(_name(l) for l, _ in hits)
                      + ". Requires review by a qualified radiologist.")
    else:
        findings = f"No finding exceeded the selected confidence threshold ({threshold:.0%})."
        impression = ("No finding flagged by the model at this threshold. This does not rule out disease; "
                      "review by a qualified radiologist is required.")
    return {"findings": findings, "impression": impression, "flagged": [l for l, _ in hits]}
