import streamlit as st
from PIL import Image
import os
import sys
import plotly.graph_objects as go
import torch
from torchvision import transforms

# FIX IMPORT
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from multimodal.diagnosis_engine import diagnose, ensemble_predict

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Alzheimer Diagnosis",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------
# DARK THEME
# -----------------------------
st.markdown("""
<style>
.stApp { background-color: #0e1117; color: white; }
h1, h2, h3 { color: #00ffe0; }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------
st.markdown("<h1 style='text-align:center;'>🧠 AI Alzheimer Diagnosis System</h1>", unsafe_allow_html=True)

# -----------------------------
# INPUT
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("Upload MRI", type=["jpg", "png", "jpeg"])

with col2:
    camera_image = st.camera_input("Capture MRI")

image = None
if uploaded_file:
    image = Image.open(uploaded_file)
elif camera_image:
    image = Image.open(camera_image)

symptoms = st.text_area("Patient Symptoms")

# -----------------------------
# PROCESS
# -----------------------------
if image:

    col1, col2 = st.columns([1,1])

    with col1:
        st.image(image, caption="Input MRI")

    temp_path = "temp.jpg"
    image.save(temp_path)

    with st.spinner("Running AI..."):

        result = diagnose(temp_path, symptoms)

        # ENSEMBLE INPUT
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225])
        ])

        img_tensor = transform(image).unsqueeze(0).to(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        ensemble_result = ensemble_predict(img_tensor)

    # -----------------------------
    # RESULTS
    # -----------------------------
    with col2:
        st.subheader("Diagnosis")
        st.success(result["diagnosis"])

        st.subheader("Confidence")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["confidence"]*100,
            gauge={'axis': {'range': [0,100]}}
        ))

        st.plotly_chart(fig)

        st.write("Agreement:", ensemble_result["agreement"]*100, "%")
        st.write(ensemble_result["status"])

    # -----------------------------
    # GRADCAM
    # -----------------------------
    st.subheader("GradCAM")
    if os.path.exists(result["gradcam_path"]):
        st.image(result["gradcam_path"])

    # -----------------------------
    # ENSEMBLE BREAKDOWN
    # -----------------------------
    st.subheader("Model Predictions")

    for name, res in ensemble_result["per_model"].items():
        st.write(f"{name}: {res['prediction']} ({res['confidence']*100:.2f}%)")

    st.bar_chart(ensemble_result["confidence_scores"])

    # -----------------------------
    # RAG
    # -----------------------------
    st.subheader("Supporting Research")

    for doc in result["knowledge"]:
        st.write("-", doc)

    # -----------------------------
    # DOWNLOAD REPORT
    # -----------------------------
    report = f"""
Diagnosis: {result['diagnosis']}
Confidence: {result['confidence']}
Agreement: {ensemble_result['agreement']}
Status: {ensemble_result['status']}
"""

    st.download_button("Download Report", report)

st.markdown("<hr><center>Research Use Only</center>", unsafe_allow_html=True)