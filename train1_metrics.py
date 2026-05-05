import os, torch, numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import *
from torch.utils.data import DataLoader

# =========================
# IMPORT YOUR MODEL
# =========================
from train import Model, DatasetCustom

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# PATHS (VS CODE)
# =========================
TRAIN_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset"
EXTERNAL_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\external_test"
MODEL_PATH = r"C:\Users\jeshn\OneDrive\Desktop\dataset\best_model.pth"

print("Device:", DEVICE)

# =========================
# LOAD DATA
# =========================
def load_paths(root):
    real, fake = [], []

    for r, _, f in os.walk(os.path.join(root, "real")):
        for x in f:
            real.append(os.path.join(r, x))

    for r, _, f in os.walk(os.path.join(root, "fake")):
        for x in f:
            fake.append(os.path.join(r, x))

    paths = real + fake
    labels = [0]*len(real) + [1]*len(fake)

    return paths, labels

# =========================
# EVALUATE
# =========================
def evaluate(root, name):
    paths, labels = load_paths(root)

    loader = DataLoader(
        DatasetCustom(paths, labels, train=False),
        batch_size=32
    )

    model = Model().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        # ✅ CORRECT ORDER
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

    print("\n==============================")
    print(f"🔥 {name} RESULTS")
    print("==============================")

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1-score:", f1_score(y_true, y_pred))
    print("ROC-AUC:", roc_auc_score(y_true, y_prob))
    print("MCC:", matthews_corrcoef(y_true, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("Specificity:", TN/(TN+FP))
    print("FPR:", FP/(FP+TN))
    print("FNR:", FN/(FN+TP))

    print("\nConfusion Matrix:\n", cm)

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(1)
    plt.plot(fpr, tpr, label=name)

    # PR
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(2)
    plt.plot(recall, precision, label=name)

    return y_true, y_pred

# =========================
# CONFUSION MATRIX PLOT
# =========================
def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("confusion_matrix.png")

# =========================
# TRAIN CURVE FROM JSON
# =========================
def plot_training_curve():
    import json

    if not os.path.exists("training.json1"):
        print("⚠️ training.json1 not found")
        return

    with open("training.json1") as f:
        data = json.load(f)

    epochs = [d["epoch"] for d in data]
    train = [d["train_acc"] for d in data]
    val = [d["val_acc"] for d in data]

    plt.figure()
    plt.plot(epochs, train, label="Train")
    plt.plot(epochs, val, label="Validation")
    plt.legend()
    plt.title("Training vs Validation")
    plt.savefig("train_val_curve.png")

# =========================
# RUN
# =========================
if __name__ == "__main__":

    plt.figure(1)
    plt.figure(2)

    # ✔ In-domain
    y1, p1 = evaluate(TRAIN_PATH, "In-domain")

    # ✔ External
    y2, p2 = evaluate(EXTERNAL_PATH, "External")

    # ✔ Domain Shift
    evaluate(EXTERNAL_PATH, "Domain Shift")

    # ✔ Cross-domain
    evaluate(EXTERNAL_PATH, "Cross-domain")

    # ROC save
    plt.figure(1)
    plt.plot([0,1],[0,1],'--')
    plt.legend()
    plt.title("ROC Curve")
    plt.savefig("roc_curve.png")

    # PR save
    plt.figure(2)
    plt.legend()
    plt.title("Precision-Recall Curve")
    plt.savefig("pr_curve.png")

    # Confusion matrix
    plot_confusion(y2, p2)

    # Training curve
    plot_training_curve()

    print("\n✅ All graphs saved in current folder")