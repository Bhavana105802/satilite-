import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from scipy import fftpack
from sklearn.model_selection import train_test_split
from sklearn.metrics import *
from tqdm import tqdm

# ===========================
# CONFIG
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20

print("Device:", DEVICE)

# ===========================
# SCAF BLOCK (UNCHANGED)
# ===========================
class SCAF(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(2.0))

    def forward(self, x):
        blur1 = nn.functional.avg_pool2d(x, 3, 1, 1)
        blur2 = nn.functional.avg_pool2d(x, 5, 1, 2)

        low = (blur1 + blur2) / 2
        residual = x - low

        weight = torch.sigmoid(self.alpha * residual)
        enhanced = residual * weight

        return low + enhanced

# ===========================
# FFT + DCT
# ===========================
def apply_fft(img):
    gray = np.mean(img, axis=2) / 255.0
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    return np.log1p(np.abs(fshift))

def apply_dct(img):
    gray = np.mean(img, axis=2) / 255.0
    dct = fftpack.dct(fftpack.dct(gray, axis=0), axis=1)
    return np.log1p(np.abs(dct))

# ===========================
# DATASET (IMPROVED)
# ===========================
class DatasetCustom(Dataset):
    def __init__(self, paths, labels, train=True):
        self.paths = paths
        self.labels = labels
        self.train = train

        if train:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(0.3,0.3,0.3),
                transforms.RandomGrayscale(p=0.1),
                transforms.ToTensor()
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor()
            ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img_np = np.array(img).astype(np.uint8)

        fft = apply_fft(img_np)
        dct = apply_dct(img_np)

        # 🔥 NORMALIZATION
        fft = (fft - fft.mean()) / (fft.std() + 1e-6)
        dct = (dct - dct.mean()) / (dct.std() + 1e-6)

        fft = torch.tensor(fft).unsqueeze(0).float()
        dct = torch.tensor(dct).unsqueeze(0).float()

        fft = nn.functional.interpolate(fft.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE)).squeeze(0)
        dct = nn.functional.interpolate(dct.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE)).squeeze(0)

        rgb = self.transform(img)

        return fft, dct, rgb, torch.tensor(self.labels[idx]).long()

# ===========================
# LOAD DATA
# ===========================
def load_data(root):
    real, fake = [], []

    for r, _, f in os.walk(os.path.join(root, "real")):
        for x in f:
            real.append(os.path.join(r, x))

    for r, _, f in os.walk(os.path.join(root, "fake")):
        for x in f:
            fake.append(os.path.join(r, x))

    paths = real + fake
    labels = [0]*len(real) + [1]*len(fake)

    tr_p, val_p, tr_l, val_l = train_test_split(
        paths, labels, test_size=0.2, stratify=labels
    )

    return (
        DataLoader(DatasetCustom(tr_p, tr_l, True), BATCH_SIZE, True),
        DataLoader(DatasetCustom(val_p, val_l, False), BATCH_SIZE, False),
        paths, labels
    )

# ===========================
# BRANCH (UNCHANGED)
# ===========================
class Branch(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,32,3,padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3,padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,3,padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4,4))
        )

    def forward(self,x):
        return self.net(x).view(x.size(0),-1)

# ===========================
# DCAF (UNCHANGED)
# ===========================
class DCAF(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim * 6, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, f1, f2, f3):
        diff12 = torch.abs(f1 - f2)
        diff13 = torch.abs(f1 - f3)
        diff23 = torch.abs(f2 - f3)

        fused = torch.cat([f1, f2, f3], dim=1)
        diff = torch.cat([diff12, diff13, diff23], dim=1)

        x = torch.cat([fused, diff], dim=1)
        return self.fc(x)

# ===========================
# MODEL (UNCHANGED)
# ===========================
class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.scaf = SCAF()

        self.fft = Branch(1)
        self.dct = Branch(1)
        self.rgb = Branch(3)

        self.dcaf = DCAF(128*4*4)

        self.fc = nn.Sequential(
            nn.Linear(128*4*4,256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256,2)
        )

    def forward(self, fft, dct, rgb):
        rgb = self.scaf(rgb)

        f1 = self.fft(fft)
        f2 = self.dct(dct)
        f3 = self.rgb(rgb)

        x = self.dcaf(f1, f2, f3)
        return self.fc(x)

# ===========================
# TRAIN + SAVE HISTORY
# ===========================
def train():
    train_loader, val_loader, all_paths, all_labels = load_data(".")

    model = Model().to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = []
    best_acc = 0

    for epoch in range(EPOCHS):

        model.train()
        correct, total = 0, 0

        for fft, dct, rgb, label in tqdm(train_loader):
            fft, dct, rgb, label = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE), label.to(DEVICE)

            optimizer.zero_grad()
            out = model(fft, dct, rgb)

            loss = criterion(out, label)
            loss += 0.001 * torch.norm(out)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            pred = out.argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        train_acc = 100 * correct / total

        # VALIDATION
        model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for fft, dct, rgb, label in val_loader:
                fft, dct, rgb, label = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE), label.to(DEVICE)
                out = model(fft, dct, rgb)
                pred = out.argmax(1)

                correct += (pred == label).sum().item()
                total += label.size(0)

        val_acc = 100 * correct / total

        history.append({
            "epoch": epoch+1,
            "train_acc": train_acc,
            "val_acc": val_acc
        })

        print(f"Epoch {epoch+1}: Train={train_acc:.2f}% | Val={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")

        scheduler.step()

    # 🔥 SAVE HISTORY
    with open("training.json1", "w") as f:
        json.dump(history, f, indent=4)

    print("🔥 Best Val:", best_acc)

    return all_paths, all_labels

# ===========================
# TEST + ALL METRICS
# ===========================
def test(paths, labels):
    model = Model()
    model.load_state_dict(torch.load("best_model.pth"))
    model.to(DEVICE)
    model.eval()

    loader = DataLoader(DatasetCustom(paths, labels, False), batch_size=32)

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for fft, dct, rgb, label in tqdm(loader):
            fft, dct, rgb = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE)

            out = model(fft, dct, rgb)
            prob = torch.softmax(out, dim=1)[:,1].cpu().numpy()
            pred = out.argmax(1).cpu().numpy()

            y_true.extend(label)
            y_pred.extend(pred)
            y_prob.extend(prob)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()

    print("\n🔥 FINAL METRICS")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1:", f1_score(y_true, y_pred))
    print("ROC-AUC:", roc_auc_score(y_true, y_prob))
    print("PR-AUC:", auc(*precision_recall_curve(y_true, y_prob)[::-1]))
    print("MCC:", matthews_corrcoef(y_true, y_pred))
    print("Balanced Acc:", balanced_accuracy_score(y_true, y_pred))
    print("FPR:", FP/(FP+TN))
    print("FNR:", FN/(FN+TP))

# ===========================
# RUN
# ===========================
if __name__ == "__main__":
    paths, labels = train()
    test(paths, labels)