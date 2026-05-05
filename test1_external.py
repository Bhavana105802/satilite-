import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from scipy import fftpack
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, matthews_corrcoef, balanced_accuracy_score
)

# ===========================
# CONFIG (CHANGE THIS PATH)
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXTERNAL_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\external_test"
MODEL_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\best_model.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 16

print("Device:", DEVICE)
print("Dataset Path:", EXTERNAL_PATH)

# ===========================
# VERIFY PATH
# ===========================
if not os.path.exists(EXTERNAL_PATH):
    raise Exception("❌ External dataset path does not exist!")

print("Folders found:", os.listdir(EXTERNAL_PATH))

# ===========================
# SCAF BLOCK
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
class ExternalDataset(Dataset):
    def __init__(self, root):
        self.paths = []
        self.labels = []

        for cls in ["real", "fake"]:
            label = 0 if cls == "real" else 1
            folder = os.path.join(root, cls)

            if not os.path.exists(folder):
                raise Exception(f"❌ Missing folder: {folder}")

            for file in os.listdir(folder):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.paths.append(os.path.join(folder, file))
                    self.labels.append(label)

        print(f"✅ Loaded {len(self.paths)} images")

        if len(self.paths) == 0:
            raise Exception("❌ No images found! Check dataset structure.")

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

        return fft, dct, rgb, self.labels[idx]

# ===========================
# MODEL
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
# TEST FUNCTION
# ===========================
def test_external():
    dataset = ExternalDataset(EXTERNAL_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    model = Model().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for fft, dct, rgb, label in tqdm(loader):
            fft, dct, rgb = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE)

            out = model(fft, dct, rgb)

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

    print("\n🔥 EXTERNAL TEST RESULTS")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1-score:", f1_score(y_true, y_pred))

    try:
        print("ROC-AUC:", roc_auc_score(y_true, y_prob))
    except:
        print("ROC-AUC: Not defined")

    print("MCC:", matthews_corrcoef(y_true, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("FPR:", FP / (FP + TN))
    print("FNR:", FN / (FN + TP))

    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

# ===========================
# RUN
# ===========================
if __name__ == "__main__":
    test_external()