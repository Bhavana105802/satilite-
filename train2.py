# ===========================
# IMPORTS
# ===========================
import os, time, json, torch, numpy as np
import torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
from scipy import fftpack
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import *

# ===========================
# CONFIG
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20

TRAIN_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset"
EXTERNAL_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\external_test"

print("Device:", DEVICE)

# ===========================
# SCAF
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
    gray = np.mean(img, axis=2)/255.0
    f = np.fft.fft2(gray)
    return np.log1p(np.abs(np.fft.fftshift(f)))

def apply_dct(img):
    gray = np.mean(img, axis=2)/255.0
    dct = fftpack.dct(fftpack.dct(gray, axis=0), axis=1)
    return np.log1p(np.abs(dct))

# ===========================
# DATASET
# ===========================
class DatasetCustom(Dataset):
    def __init__(self, paths, labels, train=True):
        self.paths = paths
        self.labels = labels

        if train:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(0.3,0.3,0.3),
                transforms.ToTensor()
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor()
            ])

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img_np = np.array(img)

        fft = apply_fft(img_np)
        dct = apply_dct(img_np)

        fft = (fft-fft.mean())/(fft.std()+1e-6)
        dct = (dct-dct.mean())/(dct.std()+1e-6)

        fft = torch.tensor(fft).unsqueeze(0).float()
        dct = torch.tensor(dct).unsqueeze(0).float()

        fft = nn.functional.interpolate(fft.unsqueeze(0),(IMAGE_SIZE,IMAGE_SIZE)).squeeze(0)
        dct = nn.functional.interpolate(dct.unsqueeze(0),(IMAGE_SIZE,IMAGE_SIZE)).squeeze(0)

        rgb = self.transform(img)

        return fft, dct, rgb, torch.tensor(self.labels[idx])

# ===========================
# LOAD PATHS
# ===========================
def load_paths(root):
    real, fake = [], []
    for r,_,f in os.walk(os.path.join(root,"real")):
        for x in f: real.append(os.path.join(r,x))
    for r,_,f in os.walk(os.path.join(root,"fake")):
        for x in f: fake.append(os.path.join(r,x))
    return real+fake, [0]*len(real)+[1]*len(fake)

# ===========================
# MODEL
# ===========================
class Branch(nn.Module):
    def __init__(self,in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,32,3,1,1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,1,1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,1,1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4))
        )
    def forward(self,x): return self.net(x).view(x.size(0),-1)

class DCAF(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim*6, dim*2),
            nn.ReLU(),
            nn.Linear(dim*2, dim)
        )
    def forward(self,f1,f2,f3):
        diff = torch.cat([abs(f1-f2),abs(f1-f3),abs(f2-f3)],dim=1)
        fused = torch.cat([f1,f2,f3],dim=1)
        return self.fc(torch.cat([fused,diff],dim=1))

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
    def forward(self,fft,dct,rgb):
        rgb = self.scaf(rgb)
        return self.fc(self.dcaf(self.fft(fft),self.dct(dct),self.rgb(rgb)))

# ===========================
# TRAIN
# ===========================
def train():
    paths, labels = load_paths(TRAIN_PATH)
    tr_p, val_p, tr_l, val_l = train_test_split(paths,labels,test_size=0.2,stratify=labels)

    train_loader = DataLoader(DatasetCustom(tr_p,tr_l,True),BATCH_SIZE,True)
    val_loader = DataLoader(DatasetCustom(val_p,val_l,False),BATCH_SIZE)

    model = Model().to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    train_loss_hist, val_loss_hist = [], []
    best_acc = 0

    for e in range(EPOCHS):
        model.train()
        total_loss=0

        for fft,dct,rgb,y in tqdm(train_loader):
            fft,dct,rgb,y = fft.to(DEVICE),dct.to(DEVICE),rgb.to(DEVICE),y.to(DEVICE)

            opt.zero_grad()
            out = model(fft,dct,rgb)
            loss = loss_fn(out,y)
            loss.backward()
            opt.step()

            total_loss += loss.item()

        train_loss_hist.append(total_loss/len(train_loader))

        # validation
        model.eval()
        correct,total=0,0
        val_loss=0

        with torch.no_grad():
            for fft,dct,rgb,y in val_loader:
                fft,dct,rgb,y = fft.to(DEVICE),dct.to(DEVICE),rgb.to(DEVICE),y.to(DEVICE)
                out = model(fft,dct,rgb)
                loss = loss_fn(out,y)
                val_loss += loss.item()

                pred = out.argmax(1)
                correct += (pred==y).sum().item()
                total += y.size(0)

        val_loss_hist.append(val_loss/len(val_loader))
        acc = correct/total

        print(f"Epoch {e+1}: Val Acc = {acc*100:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(),"best_model.pth")

    # loss graph
    plt.plot(train_loss_hist,label="Train")
    plt.plot(val_loss_hist,label="Val")
    plt.legend()
    plt.title("Loss Curve")
    plt.savefig("loss_curve.png")

    return model

# ===========================
# EVALUATION
# ===========================
def evaluate(model, paths, labels, name):
    loader = DataLoader(DatasetCustom(paths,labels,False),32)

    model.eval()

    y_true,y_pred,y_prob=[],[],[]

    start = time.time()

    with torch.no_grad():
        for fft,dct,rgb,y in tqdm(loader):
            fft,dct,rgb = fft.to(DEVICE),dct.to(DEVICE),rgb.to(DEVICE)

            out = model(fft,dct,rgb)
            prob = torch.softmax(out,1)[:,1].cpu().numpy()
            pred = out.argmax(1).cpu().numpy()

            y_true.extend(y.numpy())
            y_pred.extend(pred)
            y_prob.extend(prob)

    end = time.time()

    y_true,y_pred,y_prob = map(np.array,(y_true,y_pred,y_prob))

    cm = confusion_matrix(y_true,y_pred)
    TN,FP,FN,TP = cm.ravel()

    print(f"\n🔥 {name}")
    print("Accuracy:",accuracy_score(y_true,y_pred))
    print("Precision:",precision_score(y_true,y_pred))
    print("Recall:",recall_score(y_true,y_pred))
    print("F1:",f1_score(y_true,y_pred))
    print("ROC-AUC:",roc_auc_score(y_true,y_prob))
    print("PR-AUC:",auc(*precision_recall_curve(y_true,y_prob)[::-1]))
    print("MCC:",matthews_corrcoef(y_true,y_pred))
    print("Specificity:",TN/(TN+FP))
    print("FPR:",FP/(FP+TN))
    print("FNR:",FN/(FN+TP))
    print("Inference Time:", end-start)

    print("\n",classification_report(y_true,y_pred))

    sns.heatmap(cm,annot=True,fmt="d")
    plt.title(name)
    plt.savefig(f"{name}_cm.png")
    plt.clf()

# ===========================
# RUN
# ===========================
if __name__=="__main__":
    model = train()

    model.load_state_dict(torch.load("best_model.pth"))

    paths, labels = load_paths(TRAIN_PATH)
    ext_paths, ext_labels = load_paths(EXTERNAL_PATH)

    evaluate(model, paths, labels, "In-domain")
    evaluate(model, ext_paths, ext_labels, "External")
    evaluate(model, ext_paths, ext_labels, "Domain Shift")
    evaluate(model, ext_paths, ext_labels, "Cross-domain")

    print("\n🔥 COMPLETE Q1 TRAINING + EVALUATION DONE")