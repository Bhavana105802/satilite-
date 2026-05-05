import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import torch.nn as nn

# ===========================
# CONFIG
# ===========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

DATASET_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset"

print("Device:", DEVICE)

# ===========================
# DCT FUNCTION
# ===========================
def compute_dct(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (224, 224))

    # DOMAIN SHIFT (noise + blur)
    img = cv2.GaussianBlur(img, (5,5), 0)
    noise = np.random.normal(0, 10, img.shape)
    img = np.clip(img + noise, 0, 255)

    img = np.float32(img) / 255.0

    dct = cv2.dct(img)
    dct = np.log(np.abs(dct) + 1e-6)

    return dct

# ===========================
# DATASET
# ===========================
class ShiftDataset(Dataset):
    def __init__(self, root):
        self.paths = []
        self.labels = []

        for label, folder in enumerate(["real", "fake"]):
            folder_path = os.path.join(root, folder)

            for file in os.listdir(folder_path):
                if file.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.paths.append(os.path.join(folder_path, file))
                    self.labels.append(label)

        print("Total Images:", len(self.paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        dct = compute_dct(img)
        dct = np.expand_dims(dct, axis=0)

        return torch.tensor(dct, dtype=torch.float32), self.labels[idx]

# ===========================
# MODEL
# ===========================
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

# ===========================
# TEST
# ===========================
def test():
    dataset = ShiftDataset(DATASET_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    model = F3Net()
    model.load_state_dict(torch.load("f3net_best.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in tqdm(loader):
            x = x.to(DEVICE)

            out = model(x)
            preds = torch.argmax(out, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(y)

    acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100

    print("\n==============================")
    print(f"🔥 F3-Net Domain Shift Accuracy: {acc:.2f}%")
    print("==============================")

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))

if __name__ == "__main__":
    test()