import torch
from train import load_data
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from test_external import ExternalDataset, Model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16

# ===========================
# MODIFIED MODEL FOR ABLATION
# ===========================
class AblationModel(Model):
    def __init__(self, mode="both"):
        super().__init__()
        self.mode = mode

        # new FC for smaller inputs
        self.fc_fft = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 2)
        )

        self.fc_dct = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 2)
        )

    def forward(self, fft, dct, rgb):

        f1 = self.fft(fft).view(fft.size(0), -1)
        f2 = self.dct(dct).view(dct.size(0), -1)

        if self.mode == "fft":
            return self.fc_fft(f1)

        elif self.mode == "dct":
            return self.fc_dct(f2)

        else:  # both
            x = torch.cat([f1, f2], dim=1)
            return self.fc(x)

# ===========================
# EVALUATION FUNCTION
# ===========================
def evaluate(mode):
    print(f"\n🔍 Running Ablation: {mode.upper()}")

    train_loader, val_loader = load_data(".")
    loader = val_loader

    model = AblationModel(mode).to(DEVICE)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE), strict=False)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for fft, dct, rgb, labels in tqdm(loader):
            fft, dct = fft.to(DEVICE), dct.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(fft, dct, rgb)
            preds = outputs.argmax(1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"✅ {mode.upper()} Accuracy: {acc:.2f}%")
    return acc
# ===========================
# RUN ALL
# ===========================
if __name__ == "__main__":

    fft_acc = evaluate("fft")
    dct_acc = evaluate("dct")
    both_acc = evaluate("both")

    print("\n==============================")
    print("📊 ABLATION RESULTS")
    print("==============================")
    print(f"FFT Only   : {fft_acc:.2f}%")
    print(f"DCT Only   : {dct_acc:.2f}%")
    print(f"FFT + DCT  : {both_acc:.2f}%")
    print("==============================")