import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import ResNet50_Weights, EfficientNet_B0_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

# ===========================
# CONFIG
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# 🔥 SET YOUR DATASET PATH
DATA_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset"

# ===========================
# DATASET
# ===========================
class DatasetBaseline(Dataset):
    def __init__(self, paths, labels, train=True):
        self.paths = paths
        self.labels = labels

        if train:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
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
        img = self.transform(img)
        return img, torch.tensor(self.labels[idx]).long()

# ===========================
# LOAD DATA
# ===========================
def load_data(root):
    real, fake = [], []

    real_path = os.path.join(root, "real")
    fake_path = os.path.join(root, "fake")

    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        raise Exception("❌ Dataset folders not found. Check DATA_PATH")

    for r, _, f in os.walk(real_path):
        for x in f:
            real.append(os.path.join(r, x))

    for r, _, f in os.walk(fake_path):
        for x in f:
            fake.append(os.path.join(r, x))

    print(f"\n📊 Total Images: {len(real)+len(fake)}")
    print(f"Real: {len(real)} | Fake: {len(fake)}")

    if len(real) == 0 or len(fake) == 0:
        raise Exception("❌ No images found!")

    paths = real + fake
    labels = [0]*len(real) + [1]*len(fake)

    tr_p, val_p, tr_l, val_l = train_test_split(
        paths, labels, test_size=0.2, stratify=labels
    )

    print(f"Train: {len(tr_p)} | Val: {len(val_p)}")

    train_ds = DatasetBaseline(tr_p, tr_l, True)
    val_ds = DatasetBaseline(val_p, val_l, False)

    return (
        DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=0),
        DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=0)
    )

# ===========================
# MODELS
# ===========================
def get_resnet():
    model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model

def get_efficientnet():
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model

# ===========================
# TRAIN FUNCTION
# ===========================
def train_model(model, name, train_loader, val_loader):

    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0

    for epoch in range(EPOCHS):

        # TRAIN
        model.train()
        correct, total = 0, 0

        for img, label in tqdm(train_loader, desc=f"{name} Epoch {epoch+1}"):
            img, label = img.to(DEVICE), label.to(DEVICE)

            optimizer.zero_grad()
            out = model(img)

            loss = criterion(out, label)
            loss.backward()
            optimizer.step()

            pred = out.argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        train_acc = 100 * correct / total

        # VALIDATION
        model.eval()
        correct, total = 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for img, label in val_loader:
                img, label = img.to(DEVICE), label.to(DEVICE)

                out = model(img)
                pred = out.argmax(1)

                correct += (pred == label).sum().item()
                total += label.size(0)

                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(label.cpu().numpy())

        val_acc = 100 * correct / total

        print(f"\n{name} Epoch {epoch+1}: Train={train_acc:.2f}% | Val={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"{name}_best.pth")

    print(f"\n🔥 {name} Best Accuracy: {best_acc:.2f}%")

    # FINAL METRICS
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))

# ===========================
# MAIN
# ===========================
if __name__ == "__main__":

    print("Device:", DEVICE)
    print("Dataset Path:", DATA_PATH)

    train_loader, val_loader = load_data(DATA_PATH)

    print("\n🚀 Training ResNet50")
    train_model(get_resnet(), "ResNet50", train_loader, val_loader)

    print("\n🚀 Training EfficientNet")
    train_model(get_efficientnet(), "EfficientNet", train_loader, val_loader)