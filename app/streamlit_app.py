"""RadVLM dashboard (prototype).  Run:  streamlit run app/streamlit_app.py"""
import os, sys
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
def load_predictor(path: str):
    from radvlm.pipeline.predictor import XrayPredictor
    return XrayPredictor(path)

ckpt = st.sidebar.text_input("Detector checkpoint", "checkpoints/detector_v1/best.pt")
thr = st.sidebar.slider("Finding threshold", 0.1, 0.9, 0.5, 0.05)
st.sidebar.caption("Modules: detector + Grad-CAM (done) | template report (interim) | VLM report + consistency checker (in progress)")

if not os.path.exists(ckpt):
    st.info(f"Checkpoint not found: {ckpt}. Train the detector on Kaggle and put best.pt there.")
    st.stop()
up = st.file_uploader("Upload a chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])
if up is None:
    st.stop()

image = Image.open(up).convert("RGB")
pred = load_predictor(ckpt)
probs = pred.predict(image)
ranked = sorted(probs.items(), key=lambda t: -t[1])

c1, c2 = st.columns(2)
with c1:
    st.image(image, caption="Input X-ray", width="stretch")
with c2:
    label = st.selectbox("Explain finding (Grad-CAM)", [l for l, _ in ranked])
    heat, p = pred.explain(image, label)
    st.image(heat, caption=f"Grad-CAM: {label} (probability {p:.2f})", width="stretch")

st.subheader("Detector output (probability per finding)")
import altair as alt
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

