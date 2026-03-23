import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn
import os
import numpy as np
from collections import Counter

from rag.rag_engine import RAGEngine
from explainability.gradcam_utils import generate_gradcam


# -----------------------------
# CLASS LABELS
# -----------------------------
class_names = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented"
]


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# CONFIG
# -----------------------------
FOLDS = 5


# -----------------------------
# TRANSFORM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])


# -----------------------------
# RAG
# -----------------------------
rag = RAGEngine("rag/pubmed_abstracts.json")


# =====================================================
# 🔥 MODEL BUILDER (ALL 4 MODELS)
# =====================================================
def build_model(name):

    if name == "ResNet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, 4)

    elif name == "VGG16":
        model = models.vgg16()
        model.classifier[6] = nn.Linear(4096, 4)

    elif name == "EfficientNetB0":
        model = models.efficientnet_b0()
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)

    elif name == "VisionTransformer":
        from torchvision.models import vit_b_16
        model = vit_b_16()
        model.heads.head = nn.Linear(model.heads.head.in_features, 4)

    return model


# =====================================================
# 🚀 MODEL CACHE (LOAD ONCE)
# =====================================================
MODEL_CACHE = {}

def load_all_models():

    if MODEL_CACHE:
        return MODEL_CACHE

    print("🔄 Loading all models...")

    model_names = ["ResNet50", "VGG16", "EfficientNetB0", "VisionTransformer"]

    for name in model_names:

        MODEL_CACHE[name] = []

        for fold in range(1, FOLDS + 1):

            path = f"models/{name}_fold{fold}.pth"

            if not os.path.exists(path):
                continue

            model = build_model(name)
            model.load_state_dict(torch.load(path, map_location=device))
            model.to(device)
            model.eval()

            MODEL_CACHE[name].append(model)

    print("✅ Models cached")

    return MODEL_CACHE


# =====================================================
# 🧠 ENSEMBLE PREDICTION (FAST)
# =====================================================
def ensemble_predict(image_tensor):

    model_cache = load_all_models()

    all_predictions = []
    all_confidences = {}
    per_model_results = {}

    for name, models_list in model_cache.items():

        fold_probs = []

        for model in models_list:

            with torch.no_grad():
                output = model(image_tensor)
                probs = torch.softmax(output, dim=1)

            fold_probs.append(probs.cpu().numpy())

        if len(fold_probs) > 0:

            avg_probs = np.mean(np.array(fold_probs), axis=0)

            final_pred = np.argmax(avg_probs)
            final_conf = avg_probs[0][final_pred]

            per_model_results[name] = {
                "prediction": class_names[final_pred],
                "confidence": round(float(final_conf), 4)
            }

            all_predictions.append(final_pred)
            all_confidences[name] = float(final_conf)

    # -------------------------
    # FINAL VOTING
    # -------------------------
    vote = Counter(all_predictions)
    final_class = vote.most_common(1)[0][0]
    final_label = class_names[final_class]

    agreement_ratio = vote[final_class] / len(all_predictions)

    if agreement_ratio < 0.75:
        status = "⚠️ UNCERTAIN (Model Disagreement)"
    else:
        status = "✅ CONSISTENT"

    return {
        "final_prediction": final_label,
        "confidence": round(float(max(all_confidences.values())), 4),
        "agreement": round(agreement_ratio, 2),
        "status": status,
        "per_model": per_model_results,
        "confidence_scores": all_confidences
    }


# =====================================================
# 🔥 GRADCAM MODEL (ONLY RESNET FOR STABILITY)
# =====================================================
GRADCAM_MODEL_PATH = "models/ResNet50_best.pth"

gradcam_model = models.resnet50()
gradcam_model.fc = nn.Linear(gradcam_model.fc.in_features, 4)

gradcam_model.load_state_dict(torch.load(GRADCAM_MODEL_PATH, map_location=device))
gradcam_model.to(device)
gradcam_model.eval()


# =====================================================
# 🧠 MAIN DIAGNOSIS FUNCTION (FINAL)
# =====================================================
def diagnose(image_path, symptoms="Not provided"):

    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    # -------------------------
    # ENSEMBLE PREDICTION
    # -------------------------
    ensemble_result = ensemble_predict(img_tensor)

    diagnosis = ensemble_result["final_prediction"]
    confidence = ensemble_result["confidence"]

    # -------------------------
    # GRADCAM (ResNet only)
    # -------------------------
    os.makedirs("outputs/gradcam", exist_ok=True)

    gradcam_filename = f"gradcam_{os.path.basename(image_path)}"
    gradcam_path = os.path.join("outputs/gradcam", gradcam_filename)

    try:
        generate_gradcam(gradcam_model, image_path, gradcam_path, "resnet50")
    except Exception as e:
        gradcam_path = "GradCAM failed"
        print(e)

    # -------------------------
    # RAG
    # -------------------------
    query = f"{diagnosis} Alzheimer MRI biomarkers hippocampal atrophy clinical research"

    try:
        knowledge = rag.query(query, k=3)
    except:
        knowledge = ["RAG failed"]

    # -------------------------
    # FINAL OUTPUT
    # -------------------------
    return {
        "diagnosis": diagnosis,
        "confidence": confidence,
        "agreement": ensemble_result["agreement"],
        "status": ensemble_result["status"],
        "per_model": ensemble_result["per_model"],
        "gradcam_path": gradcam_path,
        "knowledge": knowledge,
        "symptoms": symptoms
    }