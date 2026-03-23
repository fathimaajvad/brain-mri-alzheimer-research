import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import KFold

from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

from utils.model_factory import get_model
from utils.clinical_report import generate_clinical_report
from utils.metrics import compute_metrics


# ================================
# CONFIG
# ================================

DATASET_PATH = "dataset"
BATCH_SIZE = 32
EPOCHS = 10
IMG_SIZE = 224
FOLDS = 5

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

print("\nUsing device:", device)

# ================================
# TRANSFORMS
# ================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)

class_names = dataset.classes
num_classes = len(class_names)

print("Classes:", class_names)

model_names = [
    "ResNet50",
    "VGG16",
    "EfficientNetB0",
    "VisionTransformer"
]

results = {}
roc_storage = {}

# ================================
# TRAIN FUNCTION (UNCHANGED)
# ================================

def train_model(model, name, fold, train_loader, val_loader):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scaler = GradScaler()

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        model.train()
        correct, total = 0, 0

        for images, labels in tqdm(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        print("Train Acc:", correct/total)

    torch.save(model.state_dict(), f"models/{name}_fold{fold}.pth")

# ================================
# 🔥 NEW: EVALUATION FUNCTION
# ================================

def evaluate_model(model, name, fold, val_loader):

    model = model.to(device)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    precision, recall, f1 = compute_metrics(all_labels, all_preds)

    print(f"\n{name} Fold {fold}")
    print("Accuracy:", accuracy)

    # SAVE METRICS
    with open(f"results/{name}_fold{fold}_metrics.json", "w") as f:
        json.dump({
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1)
        }, f, indent=4)

    # CONFUSION MATRIX
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title(f"{name} Fold {fold}")
    plt.savefig(f"results/{name}_fold{fold}_cm.png")
    plt.close()

    # CLINICAL REPORT
    pred_class = class_names[all_preds[0]]
    confidence = np.max(all_probs[0])

    report = generate_clinical_report(pred_class, confidence)

    with open(f"results/{name}_fold{fold}_report.txt", "w") as f:
        f.write(report)

    roc_storage[name] = (all_labels, all_probs)

    return accuracy

# ================================
# MAIN
# ================================

def main():

    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)

    for name in model_names:

        print("\n====================")
        print("MODEL:", name)
        print("====================")

        fold_acc = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(dataset), 1):

            model_path = f"models/{name}_fold{fold}.pth"

            train_subset = Subset(dataset, train_idx)
            val_subset = Subset(dataset, val_idx)

            train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

            model = get_model(name, num_classes)

            if os.path.exists(model_path):
                print(f"Fold {fold} → evaluating")
                model.load_state_dict(torch.load(model_path, map_location=device))

                acc = evaluate_model(model, name, fold, val_loader)

            else:
                print(f"Fold {fold} → training")
                train_model(model, name, fold, train_loader, val_loader)

                model.load_state_dict(torch.load(model_path, map_location=device))
                acc = evaluate_model(model, name, fold, val_loader)

            fold_acc.append(acc)

        results[name] = np.mean(fold_acc)

    # ================================
    # FINAL RESULTS
    # ================================

    with open("results/final_results.json", "w") as f:
        json.dump(results, f, indent=4)

    # MODEL COMPARISON
    plt.figure()
    plt.bar(results.keys(), results.values())
    plt.title("Model Comparison")
    plt.savefig("results/model_comparison.png")
    plt.close()

    # ROC CURVE
    plt.figure()

    for name, (labels, probs) in roc_storage.items():
        y_true = label_binarize(labels, classes=[0,1,2,3])
        y_scores = np.array(probs)

        fpr, tpr, _ = roc_curve(y_true.ravel(), y_scores.ravel())
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, label=f"{name} AUC={roc_auc:.3f}")

    plt.legend()
    plt.savefig("results/roc_curve.png")
    plt.close()

    print("\n✅ ALL RESULTS SAVED")


if __name__ == "__main__":
    main()