import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, matthews_corrcoef, balanced_accuracy_score
)

# =========================
# CONFIG (LOCAL PATHS)
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 5

TRAIN_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset"
EXTERNAL_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\external_test"

print("Device:", DEVICE)

# =========================
# DATASET
# =========================
class ImageDataset(Dataset):
    def __init__(self, root):
        self.paths = []
        self.labels = []

        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root, folder)

            if not os.path.exists(folder_path):
                raise Exception(f"❌ Missing folder: {folder_path}")

            for f in os.listdir(folder_path):
                if f.lower().endswith(('.jpg','.png','.jpeg')):
                    self.paths.append(os.path.join(folder_path, f))
                    self.labels.append(label)

        print(f"Loaded {len(self.paths)} images from {root}")

        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img), self.labels[idx]
        except:
            return self.__getitem__((idx+1)%len(self.paths))

# =========================
# MODEL (ViT)
# =========================
def get_model():
    model = models.vit_b_16(weights=None)  # offline safe
    model.heads.head = nn.Linear(model.heads.head.in_features, 2)
    return model

# =========================
# TRAIN
# =========================
def train():
    loader = DataLoader(ImageDataset(TRAIN_PATH), batch_size=BATCH_SIZE, shuffle=True)

    model = get_model().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        correct = total = 0

        for img, y in tqdm(loader):
            img, y = img.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            out = model(img)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        print(f"Epoch {epoch+1}: Accuracy = {100*correct/total:.2f}%")

    torch.save(model.state_dict(), "vit.pth")
    print("✅ Model saved as vit.pth")

# =========================
# EVALUATE
# =========================
def evaluate(path, name):
    loader = DataLoader(ImageDataset(path), batch_size=32)

    model = get_model().to(DEVICE)
    model.load_state_dict(torch.load("vit.pth", map_location=DEVICE))
    model.eval()

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for img, y in tqdm(loader):
            img = img.to(DEVICE)

            out = model(img)

            prob = torch.softmax(out, dim=1)[:,1].cpu().numpy()
            pred = out.argmax(1).cpu().numpy()

            y_true.extend(y)
            y_pred.extend(pred)
            y_prob.extend(prob)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()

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
    print("FPR:", FP / (FP + TN))
    print("FNR:", FN / (FN + TP))

    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

# =========================
# RUN
# =========================
if __name__ == "__main__":
    train()

    evaluate(TRAIN_PATH, "In-domain")
    evaluate(EXTERNAL_PATH, "External")
    evaluate(EXTERNAL_PATH, "Domain Shift")