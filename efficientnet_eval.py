import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, matthews_corrcoef, balanced_accuracy_score,
    roc_curve, precision_recall_curve
)

# =========================
# CONFIG
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\external_test"
MODEL_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\EfficientNet_best.pth"

BATCH_SIZE = 32
IMG_SIZE = 224

print("Device:", DEVICE)

# =========================
# DATASET
# =========================
class ImageDataset(Dataset):
    def __init__(self, root):
        self.paths, self.labels = [], []

        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root, folder)

            if not os.path.exists(folder_path):
                raise Exception(f"Missing folder: {folder_path}")

            for f in os.listdir(folder_path):
                if f.lower().endswith(('.jpg','.png','.jpeg')):
                    self.paths.append(os.path.join(folder_path, f))
                    self.labels.append(label)

        print(f"Loaded {len(self.paths)} images from {root}")

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img), self.labels[idx]
        except:
            return self.__getitem__((idx+1) % len(self.paths))

# =========================
# MODEL
# =========================
def get_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model

# =========================
# EVALUATION FUNCTION
# =========================
def evaluate(name):
    dataset = ImageDataset(DATASET_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    model = get_model().to(DEVICE)

    if not os.path.exists(MODEL_PATH):
        raise Exception("Model not found!")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for img, label in tqdm(loader):
            img = img.to(DEVICE)

            out = model(img)

            prob = torch.softmax(out, dim=1)[:,1].cpu().numpy()
            pred = out.argmax(1).cpu().numpy()

            y_true.extend(label.numpy())
            y_pred.extend(pred)
            y_prob.extend(prob)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()

    specificity = TN / (TN + FP)

    print("\n==============================")
    print(f"🔥 {name} RESULTS")
    print("==============================")

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1-score:", f1_score(y_true, y_pred))
    print("ROC-AUC:", roc_auc_score(y_true, y_prob))
    print("MCC:", matthews_corrcoef(y_true, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("Specificity:", specificity)
    print("FPR:", FP / (FP + TN))
    print("FNR:", FN / (FN + TP))

    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

    # =========================
    # CONFUSION MATRIX HEATMAP
    # =========================
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{name}_confusion_matrix.png")

    # =========================
    # ROC CURVE
    # =========================
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_prob):.3f}")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"{name} ROC Curve")
    plt.legend()
    plt.savefig(f"{name}_roc.png")

    # =========================
    # PRECISION-RECALL CURVE
    # =========================
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{name} PR Curve")
    plt.savefig(f"{name}_pr.png")

    print(f"\n✅ Graphs saved for {name}")

# =========================
# RUN
# =========================
if __name__ == "__main__":
    evaluate("External Test")
    evaluate("Domain Shift")
    evaluate("Cross Domain")