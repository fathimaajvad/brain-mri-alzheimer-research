# 🧠 Multimodal Alzheimer MRI Diagnosis & Evidence-Aware Decision Support

<p align="center">
  <img src="https://img.shields.io/badge/AI-Healthcare-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Deep%20Learning-Ensemble-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Explainability-GradCAM-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/RAG-FAISS%20%2B%20Embeddings-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-yellow?style=for-the-badge" />
</p>

<p align="center">
  <b>A research-grade multimodal AI system for Alzheimer diagnosis from MRI with explainability and evidence retrieval</b>
</p>

---

## 🌐 Overview

This project is an **end-to-end multimodal Alzheimer diagnosis system** designed as a **clinical decision-support prototype**, not just a classifier.

Unlike traditional pipelines, this system integrates:

* 🧠 **Deep Learning Ensemble (4 architectures)**
* 🔍 **Grad-CAM Explainability**
* 📚 **Biomedical Knowledge Retrieval (RAG)**
* ⚖️ **Uncertainty-Aware Predictions**
* 🌐 **Deployment via API, Script, and Web UI**

---

## ⚡ Key Highlights

✨ Cross-architecture ensemble (ResNet50, VGG16, EfficientNetB0, Vision Transformer)
✨ Fold-based checkpoint loading & averaging
✨ Agreement-aware uncertainty detection
✨ Grad-CAM heatmap generation in inference pipeline
✨ FAISS-based semantic retrieval from PubMed abstracts
✨ Fully integrated multimodal output

---

## 🎯 Objective

Build a system that can:

* Classify Alzheimer stages from MRI
* Explain predictions visually
* Provide supporting biomedical evidence
* Operate as a real-world deployable pipeline

---

## 🧬 Target Classes

| Class            |
| ---------------- |
| NonDemented      |
| VeryMildDemented |
| MildDemented     |
| ModerateDemented |

---

## 🧠 Models Used

| Model              | Type        | Role                          |
| ------------------ | ----------- | ----------------------------- |
| ResNet50           | CNN         | Feature extraction + Grad-CAM |
| VGG16              | CNN         | Baseline                      |
| EfficientNetB0     | CNN         | Efficient scaling             |
| Vision Transformer | Transformer | Global attention modeling     |

---

## 🏗️ System Architecture

<img width="2031" height="2329" alt="mermaid-diagram (7)" src="https://github.com/user-attachments/assets/1752aeaf-6cdb-42ca-9ce4-14f074999de4" />


Core pipeline:

* Input MRI
* Ensemble inference
* Agreement + confidence computation
* Explainability generation
* Knowledge retrieval
* Unified structured output

---

## 🔁 End-to-End Workflow

1. MRI image input (script / API / UI)
2. Preprocessing (224×224 + normalization)
3. Multi-model ensemble inference
4. Agreement & uncertainty computation
5. Grad-CAM heatmap generation
6. RAG-based literature retrieval
7. Structured multimodal output

---

## 🧠 Inference Output Example

```json
{
  "diagnosis": "VeryMildDemented",
  "confidence": 0.91,
  "agreement": 0.75,
  "status": "CONSISTENT",
  "per_model": {...},
  "gradcam_path": "outputs/gradcam/...",
  "knowledge": ["..."],
  "symptoms": "optional"
}
```

---

## 📂 Project Structure

```
brain-mri-alzheimer-research/
├── api/
├── app/
├── dataset/
├── explainability/
├── multimodal/
├── rag/
├── models/
├── checkpoints/
├── outputs/
├── results/
├── utils/
├── main.py
├── train_models_research.py
└── requirements.txt
```

---

## ⚙️ Setup

```bash
git clone https://github.com/YOUR_USERNAME/brain-mri-alzheimer-research.git
cd brain-mri-alzheimer-research

python -m venv .venv
.venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

---

## 📥 Dataset & Models

Due to size constraints, dataset and trained models are not included.

- Dataset: Available upon request / Google Drive link
- Models: Available upon request / Google Drive link

## ▶️ Run Modes

### 🟢 Script

```bash
python main.py
```

### 🌐 Web UI

```bash
streamlit run app/app.py
```

### 🔌 API

```bash
python -m uvicorn api.main:app --reload
```

---

## 📊 Research Pipeline

Handled by:

📄 `train_models_research.py`

Includes:

* K-Fold training
* Multi-model support
* Metrics tracking
* Confusion matrices
* ROC curves
* Model comparison
* Clinical reports

---

## 📊 Evaluation Outputs

Stored in `results/`:

* Metrics JSON
* Confusion matrices
* ROC plots
* Clinical summaries

---

## ✅ Strengths

✔ Multimodal output
✔ Ensemble + uncertainty awareness
✔ Explainability integrated
✔ Evidence-backed predictions
✔ Research-grade pipeline

---

## ⚠️ Limitations

* Not clinically certified
* Dataset-dependent
* RAG provides contextual evidence only

---

## 🔭 Future Work

* Uncertainty calibration
* External validation
* DICOM support
* Clinical reporting improvements

---

## 🩺 Responsible Use

⚠️ For **research and educational purposes only**
Not a substitute for professional medical diagnosis

---

## 👩‍💻 Author

**Fathima P Ajvad**
B.Tech CSE (AI)

---

## ⭐ Status

🚧 Active Research & Development
