import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    matthews_corrcoef, balanced_accuracy_score,
    precision_recall_curve, auc
)
from torch.utils.data import Dataset, DataLoader

# ==============================
# CONFIG
# ==============================
DATASET_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset"
BATCH_SIZE = 32
EPOCHS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

# ==============================
# LOAD DATA
# ==============================
def load_paths(dataset_path):
    paths, labels = [], []

    for label, folder in enumerate(["real", "fake"]):
        folder_path = os.path.join(dataset_path, folder)

        if not os.path.exists(folder_path):
            print("❌ Missing:", folder_path)
            continue

        for file in os.listdir(folder_path):
            if file.lower().endswith((".jpg", ".png", ".jpeg")):
                paths.append(os.path.join(folder_path, file))
                labels.append(label)

    return paths, labels

# ==============================
# DCT
# ==============================
def compute_dct(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (224, 224))
    img = np.float32(img) / 255.0

    dct = cv2.dct(img)
    dct = np.log(np.abs(dct) + 1e-6)

    return dct

# ==============================
# DATASET
# ==============================
class F3Dataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])

        if img is None:
            return torch.zeros((1, 224, 224)), 0

        dct = compute_dct(img)
        dct = np.expand_dims(dct, axis=0)

        return torch.tensor(dct, dtype=torch.float32), self.labels[idx]

# ==============================
# MODEL
# ==============================
class F3Net(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),

            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),

            nn.Flatten(),
            nn.Linear(32 * 56 * 56, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.net(x)

# ==============================
# TRAIN
# ==============================
def train_model(model, train_loader, val_loader):
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_acc = 0

    for epoch in range(EPOCHS):
        model.train()
        correct, total = 0, 0

        for x, y in tqdm(train_loader):
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(out, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        train_acc = correct / total * 100
        val_acc = evaluate(model, val_loader)

        print(f"Epoch {epoch+1}: Train={train_acc:.2f}% | Val={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "f3net_best.pth")

    print("🔥 Best Val Accuracy:", best_acc)

# ==============================
# VALIDATION
# ==============================
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            preds = torch.argmax(out, dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / total * 100

# ==============================
# FULL TEST + ALL METRICS
# ==============================
def test_full(model, paths, labels):
    model.load_state_dict(torch.load("f3net_best.pth"))
    model.to(DEVICE)
    model.eval()

    dataset = F3Dataset(paths, labels)
    loader = DataLoader(dataset, batch_size=32)

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for x, y in tqdm(loader):
            x = x.to(DEVICE)
            out = model(x)

            probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(out, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(y.numpy())
            all_probs.extend(probs)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    # BASIC
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    # CONFUSION
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()

    specificity = TN / (TN + FP)
    fpr = FP / (FP + TN)
    fnr = FN / (FN + TP)

    # ADVANCED
    roc_auc = roc_auc_score(y_true, y_prob)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall_curve, precision_curve)

    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # PRINT
    print("\n==============================")
    print("🔥 F3-Net FINAL RESULTS")
    print("==============================")

    print(f"Accuracy: {acc*100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"FPR: {fpr:.4f}")
    print(f"FNR: {fnr:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

# ==============================
# MAIN
# ==============================
def main():
    paths, labels = load_paths(DATASET_PATH)

    print("Total Images:", len(paths))

    train_p, val_p, train_l, val_l = train_test_split(
        paths, labels, test_size=0.2, stratify=labels, random_state=42
    )

    train_dataset = F3Dataset(train_p, train_l)
    val_dataset = F3Dataset(val_p, val_l)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model = F3Net()

    train_model(model, train_loader, val_loader)
    test_full(model, paths, labels)

if __name__ == "__main__":
    main()