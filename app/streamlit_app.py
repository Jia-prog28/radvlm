"""RadVLM dashboard (prototype).  Run:  streamlit run app/streamlit_app.py"""
import os, sys
import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.report.template import build_report

st.set_page_config(page_title="RadVLM", layout="wide")
st.title("RadVLM: chest X-ray analysis (research prototype)")
st.warning("Research prototype for education. Not a medical device. Output is preliminary and must be "
           "reviewed by a qualified professional. Uploaded images are not stored.")

@st.cache_resource
def load_ours(path: str):
    from radvlm.pipeline.predictor import XrayPredictor
    return XrayPredictor(path)

@st.cache_resource
def load_baseline():
    from radvlm.pipeline.predictor import TXVPredictor
    return TXVPredictor()

mode = st.sidebar.radio("Detector", ["Our model (best.pt)", "Pretrained baseline (TorchXRayVision)"])
thr = st.sidebar.slider("Finding threshold", 0.1, 0.9, 0.5, 0.05)
if mode.startswith("Our"):
    ckpt = st.sidebar.text_input("Detector checkpoint", "checkpoints/detector_v1/best.pt")
    st.sidebar.caption("Our DenseNet-121, trained on NIH ChestX-ray14.")
    if not os.path.exists(ckpt):
        st.info(f"Checkpoint not found: {ckpt}. Train the detector on Kaggle and put best.pt there, "
                "or switch to the pretrained baseline in the sidebar.")
        st.stop()
    get_predictor = lambda: load_ours(ckpt)
else:
    st.sidebar.caption("Pretrained by the TorchXRayVision authors, not trained by us. Interim baseline only.")
    get_predictor = load_baseline
st.sidebar.caption("Modules: detector + Grad-CAM (done) | template report (interim) | VLM report + consistency checker (in progress)")

up = st.file_uploader("Upload a chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])
if up is None:
    st.stop()

image = Image.open(up).convert("RGB")
with st.spinner("Loading detector (the first run may download weights)..."):
    pred = get_predictor()
probs = pred.predict(image)
ranked = sorted(probs.items(), key=lambda t: -t[1])

c1, c2 = st.columns(2)
with c1:
    st.image(image, caption="Input X-ray", width="stretch")
with c2:
    label = st.selectbox("Explain finding (Grad-CAM)", [l for l, _ in ranked])
    heat, _ = pred.explain(image, label)
    st.image(heat, caption=f"Grad-CAM: {label} (probability {probs[label]:.2f})", width="stretch")

st.subheader("Detector output (probability per finding)")
chart_df = pd.DataFrame(ranked, columns=["finding", "probability"])
bars = alt.Chart(chart_df).mark_bar().encode(
    y=alt.Y("finding:N", sort="-x", title=None),
    x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="probability"),
    tooltip=["finding", alt.Tooltip("probability:Q", format=".2f")])
rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color="red").encode(x="t:Q")
st.altair_chart(bars + rule, width="stretch")

rep = build_report(probs, threshold=thr)
st.subheader("Preliminary report (template-based, interim)")
st.markdown(f"**Findings:** {rep['findings']}")
st.markdown(f"**Impression:** {rep['impression']}")
st.caption("This text is generated from detector output with a fixed template. The vision-language report generator "
           "and the report-vs-finding consistency checker are the next modules.")


# ---- Consistency check (prototype) ----
from radvlm.consistency.checker import check_report
st.divider()
st.subheader("Consistency check: does a report agree with the image-based findings?")
st.caption("Paste any report (for example the real IU report of this image). Its statements are compared with the detector output above.")
report_text = st.text_area("Report text", height=140, placeholder="Findings: ... Impression: ...")
if report_text.strip():
    result = check_report(report_text, probs, threshold=thr)
    if not result["flags"]:
        st.success("No contradiction found between the report and the detector output.")
    for f in result["flags"]:
        (st.error if f["severity"] == "contradiction" else st.info)(f["message"])
    with st.expander("What the checker read from the report"):
        st.dataframe(pd.DataFrame(result["table"]))
