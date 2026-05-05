import os, json, time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision import models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from scipy import fftpack

# ===========================
# CONFIG
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 8  # keep small for ablations; you can raise to 10–12
LR = 1e-3
WEIGHT_DECAY = 1e-3
NUM_WORKERS = 4

ROOT = "."  # dataset root with ./real and ./fake

# ===========================
# FFT / DCT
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
class DualDomainDataset(Dataset):
    def __init__(self, paths, labels, train=True):
        self.paths = paths
        self.labels = labels
        self.train = train
        self.tf = T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.RandomHorizontalFlip() if train else T.Lambda(lambda x: x),
            T.RandomRotation(10) if train else T.Lambda(lambda x: x),
            T.ToTensor()
        ])

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
        img_np = np.array(img)

        rgb = self.tf(img)

        fft = apply_fft(img_np)
        dct = apply_dct(img_np)

        fft = torch.tensor(fft).unsqueeze(0).float()
        dct = torch.tensor(dct).unsqueeze(0).float()

        fft = nn.functional.interpolate(fft.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE)).squeeze(0)
        dct = nn.functional.interpolate(dct.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE)).squeeze(0)

        return fft, dct, rgb, torch.tensor(self.labels[idx]).long()

def load_data(root=ROOT):
    real, fake = [], []
    for r,_,f in os.walk(os.path.join(root,"real")):
        for x in f: real.append(os.path.join(r,x))
    for r,_,f in os.walk(os.path.join(root,"fake")):
        for x in f: fake.append(os.path.join(r,x))

    paths = real + fake
    labels = [0]*len(real) + [1]*len(fake)

    tr_p, val_p, tr_l, val_l = train_test_split(
        paths, labels, test_size=0.2, stratify=labels, random_state=42
    )

    train_ds = DualDomainDataset(tr_p, tr_l, True)
    val_ds   = DualDomainDataset(val_p, val_l, False)

    train_dl = DataLoader(train_ds, BATCH_SIZE, True, num_workers=NUM_WORKERS, pin_memory=True)
    val_dl   = DataLoader(val_ds, BATCH_SIZE, False, num_workers=NUM_WORKERS, pin_memory=True)
    return train_dl, val_dl

# ===========================
# BUILDING BLOCKS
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
        w = torch.sigmoid(self.alpha * residual)
        return low + residual * w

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
        feat = self.net(x)
        return feat.view(x.size(0), -1)

class DCAF(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim*6, dim*2),
            nn.ReLU(),
            nn.Linear(dim*2, dim)
        )

    def forward(self, f1, f2, f3):
        d12 = torch.abs(f1 - f2)
        d13 = torch.abs(f1 - f3)
        d23 = torch.abs(f2 - f3)
        fused = torch.cat([f1, f2, f3], dim=1)
        diff  = torch.cat([d12, d13, d23], dim=1)
        x = torch.cat([fused, diff], dim=1)
        return self.fc(x)

# ===========================
# MODEL (configurable)
# ===========================
class FullModel(nn.Module):
    def __init__(self, use_fft=True, use_dct=True, use_rgb=True, use_scaf=True, use_dcaf=True):
        super().__init__()
        self.use_fft = use_fft
        self.use_dct = use_dct
        self.use_rgb = use_rgb
        self.use_scaf = use_scaf
        self.use_dcaf = use_dcaf

        self.scaf = SCAF()

        if use_fft: self.fft = Branch(1)
        if use_dct: self.dct = Branch(1)
        if use_rgb: self.rgb = Branch(3)

        self.dim = 128*4*4
        if use_dcaf:
            self.dcaf = DCAF(self.dim)

        # fallback concat head (no DCAF)
        in_mult = int(use_fft) + int(use_dct) + int(use_rgb)
        self.fc_cat = nn.Sequential(
            nn.Linear(self.dim * in_mult, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

        self.fc = nn.Sequential(
            nn.Linear(self.dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, fft, dct, rgb):
        feats = []

        if self.use_rgb:
            x = self.scaf(rgb) if self.use_scaf else rgb
            f3 = self.rgb(x); feats.append(f3)
        else:
            f3 = None

        if self.use_fft:
            f1 = self.fft(fft); feats.append(f1)
        else:
            f1 = None

        if self.use_dct:
            f2 = self.dct(dct); feats.append(f2)
        else:
            f2 = None

        if self.use_dcaf and self.use_fft and self.use_dct and self.use_rgb:
            x = self.dcaf(f1, f2, f3)
            return self.fc(x)
        else:
            x = torch.cat(feats, dim=1)
            return self.fc_cat(x)

# ===========================
# BASELINES
# ===========================
class ResNet50Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.net.fc = nn.Linear(self.net.fc.in_features, 2)

    def forward(self, fft, dct, rgb):
        return self.net(rgb)

class EfficientNetBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.net.classifier[1] = nn.Linear(self.net.classifier[1].in_features, 2)

    def forward(self, fft, dct, rgb):
        return self.net(rgb)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,32,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,1,1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,1,1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4))
        )
        self.fc = nn.Sequential(
            nn.Linear(128*4*4,256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256,2)
        )

    def forward(self, fft, dct, rgb):
        x = self.net(rgb).view(rgb.size(0), -1)
        return self.fc(x)

# ===========================
# TRAIN / EVAL
# ===========================
def train_one_epoch(model, loader, opt, crit):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for fft, dct, rgb, y in loader:
        fft, dct, rgb, y = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        out = model(fft, dct, rgb)
        loss = crit(out, y)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * y.size(0)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for fft, dct, rgb, y in loader:
        fft, dct, rgb = fft.to(DEVICE), dct.to(DEVICE), rgb.to(DEVICE)
        out = model(fft, dct, rgb)
        pred = out.argmax(1).cpu().numpy()
        y_pred.extend(pred.tolist())
        y_true.extend(y.numpy().tolist())

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm}

def run_experiment(name, model, train_dl, val_dl):
    model = model.to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss()

    best = 0.0
    history = []
    for ep in range(EPOCHS):
        tl, ta = train_one_epoch(model, train_dl, opt, crit)
        metrics = evaluate(model, val_dl)
        history.append({"epoch": ep+1, "train_acc": ta, "val_acc": metrics["accuracy"]})
        if metrics["accuracy"] > best:
            best = metrics["accuracy"]
            torch.save(model.state_dict(), f"{name}_best.pth")

        print(f"[{name}] Ep {ep+1}: Train={ta*100:.2f}% | Val={metrics['accuracy']*100:.2f}%")

    final = evaluate(model, val_dl)
    out = {"name": name, "best_val_acc": best, "final_metrics": final, "history": history}
    with open(f"{name}_results.json","w") as f:
        json.dump(out, f, indent=2)
    return out

# ===========================
# MAIN: ABLATIONS + BASELINES
# ===========================
if __name__ == "__main__":
    train_dl, val_dl = load_data()

    experiments = [
        # Full
        ("full", FullModel(True, True, True, True, True)),
        # Ablations
        ("no_fft", FullModel(False, True, True, True, True)),
        ("no_dct", FullModel(True, False, True, True, True)),
        ("no_dcaf", FullModel(True, True, True, True, False)),
        ("no_scaf", FullModel(True, True, True, False, True)),
        # Baselines
        ("resnet50", ResNet50Baseline()),
        ("efficientnet_b0", EfficientNetBaseline()),
        ("simple_cnn", SimpleCNN()),
    ]

    all_results = []
    for name, model in experiments:
        print(f"\n==== Running: {name} ====")
        res = run_experiment(name, model, train_dl, val_dl)
        all_results.append(res)

    with open("all_results_summary.json","w") as f:
        json.dump(all_results, f, indent=2)

    print("\nSaved all results to all_results_summary.json")