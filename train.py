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
from tqdm import tqdm

# ===========================
# CONFIG
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20   # increased

print("Device:", DEVICE)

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
# DATASET
# ===========================
class DatasetCustom(Dataset):
    def __init__(self, paths, labels, train=True):
        self.paths = paths
        self.labels = labels
        self.train = train

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img_np = np.array(img).astype(np.uint8)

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

    print(f"\n📊 Total Images: {len(paths)}")
    print(f"Real: {len(real)} | Fake: {len(fake)}")

    tr_p, val_p, tr_l, val_l = train_test_split(
        paths, labels, test_size=0.2, stratify=labels
    )

    print(f"Train: {len(tr_p)} | Val: {len(val_p)}")

    train_ds = DatasetCustom(tr_p, tr_l, True)
    val_ds = DatasetCustom(val_p, val_l, False)

    return (
        DataLoader(train_ds, BATCH_SIZE, True),
        DataLoader(val_ds, BATCH_SIZE, False)
    )

# ===========================
# BRANCH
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
# DCAF FIXED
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
# MODEL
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
# TRAIN
# ===========================
def train():
    train_loader, val_loader = load_data(".")

    model = Model().to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, 5, 0.5)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    train_hist, val_hist = [], []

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
            optimizer.step()

            pred = out.argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        train_acc = 100 * correct / total
        train_hist.append(train_acc)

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
        val_hist.append(val_acc)

        print(f"Epoch {epoch+1}: Train={train_acc:.2f}% | Val={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")

        scheduler.step()

    with open("training_history.json", "w") as f:
        json.dump({"train": train_hist, "val": val_hist}, f, indent=4)

    print("\n✅ Training Complete")
    print(f"🔥 Best Val Accuracy: {best_acc:.2f}%")

# ===========================
if __name__ == "__main__":
    train()