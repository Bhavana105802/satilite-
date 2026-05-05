import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
from scipy import fftpack
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix

# ===========================
# CONFIG
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16

print("Device:", DEVICE)

# ===========================
# DOMAIN SHIFT AUGMENTATIONS
# ===========================
def apply_domain_shift(img):

    # Blur
    if np.random.rand() < 0.5:
        img = cv2.GaussianBlur(img, (7,7), 2)

    # Noise
    if np.random.rand() < 0.5:
        noise = np.random.normal(0, 10, img.shape)
        img = np.clip(img + noise, 0, 255)

    # JPEG compression
    if np.random.rand() < 0.5:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
        _, encimg = cv2.imencode('.jpg', img.astype(np.uint8), encode_param)
        img = cv2.imdecode(encimg, 1)

    # Brightness shift
    if np.random.rand() < 0.5:
        img = np.clip(img * (0.7 + 0.6*np.random.rand()), 0, 255)

    return img.astype(np.uint8)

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
class DomainShiftDataset(Dataset):
    def __init__(self, root):
        self.paths = []
        self.labels = []

        for cls in ["real", "fake"]:
            label = 0 if cls == "real" else 1
            folder = os.path.join(root, cls)

            for r, _, f in os.walk(folder):
                for x in f:
                    if x.lower().endswith(('.jpg','.png','.jpeg')):
                        self.paths.append(os.path.join(r,x))
                        self.labels.append(label)

        print(f"Total Images: {len(self.paths)}")

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img_np = np.array(img).astype(np.uint8)

        # APPLY DOMAIN SHIFT HERE
        img_np = apply_domain_shift(img_np)

        fft = apply_fft(img_np)
        dct = apply_dct(img_np)

        fft = torch.tensor(fft).unsqueeze(0).float()
        dct = torch.tensor(dct).unsqueeze(0).float()

        fft = nn.functional.interpolate(fft.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE)).squeeze(0)
        dct = nn.functional.interpolate(dct.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE)).squeeze(0)

        rgb = self.transform(Image.fromarray(img_np))

        return fft, dct, rgb, self.labels[idx]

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
# TEST
# ===========================
def test():
    dataset = DomainShiftDataset(".")
    loader = DataLoader(dataset, BATCH_SIZE, False)

    model = Model().to(DEVICE)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.eval()

    preds, labels = [], []

    with torch.no_grad():
        for fft, dct, rgb, label in tqdm(loader):
            fft, dct, rgb = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE)

            out = model(fft, dct, rgb)
            pred = out.argmax(1).cpu().numpy()

            preds.extend(pred)
            labels.extend(label)

    acc = np.mean(np.array(preds) == np.array(labels)) * 100

    print("\n==============================")
    print(f"🔥 Domain Shift Accuracy: {acc:.2f}%")
    print("==============================\n")

    print("Confusion Matrix:")
    print(confusion_matrix(labels, preds))

    print("\nClassification Report:")
    print(classification_report(labels, preds))

# ===========================
if __name__ == "__main__":
    test()