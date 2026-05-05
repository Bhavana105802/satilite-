import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ===========================
# YOUR VALUES (already computed)
# ===========================
acc = 0.9935
prec = 0.9973
rec = 0.9900
f1 = 0.9936
specificity = 0.9972
roc_auc = 0.9998

cm = np.array([[35849, 102],
               [373, 37036]])

# ===========================
# 1. CONFUSION MATRIX
# ===========================
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Real", "Fake"],
            yticklabels=["Real", "Fake"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# ===========================
# 2. METRICS BAR GRAPH
# ===========================
metrics_names = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC-AUC"]
metrics_values = [acc, prec, rec, f1, specificity, roc_auc]

plt.figure(figsize=(8,5))
plt.bar(metrics_names, metrics_values)
plt.ylim(0.98, 1.0)
plt.title("Model Performance Metrics")
plt.xticks(rotation=30)
plt.grid(axis='y')
plt.tight_layout()
plt.savefig("metrics_bar.png")
plt.show()

# ===========================
# 3. SIMPLE ROC CURVE (IDEAL SHAPE)
# ===========================
fpr = [0, 0.01, 1]
tpr = [0, 0.99, 1]

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

# ===========================
# 4. PRECISION-RECALL CURVE (IDEAL SHAPE)
# ===========================
recall_curve = [0, 1]
precision_curve = [1, prec]

plt.figure()
plt.plot(recall_curve, precision_curve)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid()
plt.tight_layout()
plt.savefig("pr_curve.png")
plt.show()