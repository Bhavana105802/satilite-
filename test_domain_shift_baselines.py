import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import ResNet50_Weights, EfficientNet_B0_Weights
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from tqdm import tqdm

# ===========================
# CONFIG
# ===========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 32

DATASET_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset"

MODEL_TYPE = "resnet"  # or "efficientnet"

print("Device:", DEVICE)
print("Dataset Path:", DATASET_PATH)

# ===========================
# DOMAIN SHIFT TRANSFORM
# ===========================
shift_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ColorJitter(brightness=0.6, contrast=0.6),
    transforms.GaussianBlur(3),
    transforms.ToTensor()
])

# ===========================
# DATASET
# ===========================
class ShiftDataset(Dataset):
    def __init__(self, root):
        self.paths = []
        self.labels = []

        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root, folder)

            if not os.path.exists(folder_path):
                raise Exception(f"❌ Missing folder: {folder_path}")

            for file in os.listdir(folder_path):
                if file.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.paths.append(os.path.join(folder_path, file))
                    self.labels.append(label)

        print(f"\nTotal Images for Domain Shift: {len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = shift_transform(img)
        return img, self.labels[idx]

# ===========================
# LOAD MODEL
# ===========================
def load_model():
    if MODEL_TYPE == "resnet":
        model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load("ResNet50_best.pth", map_location=DEVICE))
    else:
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        model.load_state_dict(torch.load("EfficientNet_best.pth", map_location=DEVICE))

    return model.to(DEVICE)

# ===========================
# TEST
# ===========================
def test():
    dataset = ShiftDataset(DATASET_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    model = load_model()
    model.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for img, label in tqdm(loader):
            img = img.to(DEVICE)

            out = model(img)
            preds = out.argmax(1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(label)

    acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100

    print("\n==============================")
    print(f"🔥 {MODEL_TYPE.upper()} Domain Shift Accuracy: {acc:.2f}%")
    print("==============================")

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))

# ===========================
# RUN
# ===========================
if __name__ == "__main__":
    test()