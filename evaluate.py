import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from scipy import fftpack
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, log_loss,
    matthews_corrcoef, cohen_kappa_score
)

# ===========================
# CONFIG (CHANGE THESE PATHS)
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16

DATA_PATH = "C:/Users/jeshn/OneDrive/Desktop/dataset"   # your dataset folder
MODEL_PATH = "C:/Users/jeshn/OneDrive/Desktop/dataset/best_model.pth"

print("Device:", DEVICE)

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
# DATASET
# ===========================
class DatasetCustom(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img_np = np.array(img)

        fft = apply_fft(img_np)
        dct = apply_dct(img_np)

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

    print(f"Total Images: {len(paths)}")

    dataset = DatasetCustom(paths, labels)
    return DataLoader(dataset, BATCH_SIZE, shuffle=False)

# ===========================
# MODEL (SAME AS TRAIN)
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
        return low + residual * weight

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
# EVALUATION
# ===========================
def evaluate():
    loader = load_data(DATA_PATH)

    model = Model().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for fft, dct, rgb, label in loader:
            fft, dct, rgb = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE)

            out = model(fft, dct, rgb)
            probs = torch.softmax(out, dim=1)[:,1]

            preds = out.argmax(1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(label.numpy())
            all_probs.extend(probs.cpu().numpy())

    # METRICS
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp)
    balanced_acc = (rec + specificity) / 2
    roc_auc = roc_auc_score(all_labels, all_probs)
    mcc = matthews_corrcoef(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    logloss = log_loss(all_labels, all_probs)

    print("\n🔥 FULL EVALUATION RESULTS")
    print("="*40)
    print(f"Accuracy        : {acc:.4f}")
    print(f"Precision       : {prec:.4f}")
    print(f"Recall          : {rec:.4f}")
    print(f"F1 Score        : {f1:.4f}")
    print(f"Specificity     : {specificity:.4f}")
    print(f"Balanced Acc    : {balanced_acc:.4f}")
    print(f"ROC-AUC         : {roc_auc:.4f}")
    print(f"MCC             : {mcc:.4f}")
    print(f"Cohen Kappa     : {kappa:.4f}")
    print(f"Log Loss        : {logloss:.4f}")
    print("\nConfusion Matrix:\n", cm)

# ===========================
if __name__ == "__main__":
    evaluate()