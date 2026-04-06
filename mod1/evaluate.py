import torch
import timm
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)
from tqdm import tqdm
import seaborn as sns
import random
from dataset import PathologyDataset

# ── 1. LOAD MODEL ─────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=2)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model = model.to(device)
model.eval()
print("Model loaded!")

# ── 2. LOAD 1000 RANDOM TEST IMAGES ──────────────────────
test_ds  = PathologyDataset("data/processed", split="test")
indices  = random.sample(range(len(test_ds)), 1000)
subset   = Subset(test_ds, indices)
loader   = DataLoader(subset, batch_size=32, shuffle=False, num_workers=0)
print(f"Testing on 1000 random samples...")

# ── 3. RUN PREDICTIONS ────────────────────────────────────
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for imgs, labels in tqdm(loader, desc="Evaluating"):
        imgs    = imgs.to(device)
        outputs = model(imgs)
        probs   = outputs.softmax(dim=1)[:, 1].cpu().numpy()
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

# ── 4. PRINT REPORT ───────────────────────────────────────
print("\n" + "="*50)
print("FINAL EVALUATION REPORT (1000 samples)")
print("="*50)
print(classification_report(all_labels, all_preds,
                             target_names=["Normal", "Tumor"]))
auc = roc_auc_score(all_labels, all_probs)
print(f"AUC-ROC Score : {auc:.4f}")
print("="*50)

# ── 5. CONFUSION MATRIX ───────────────────────────────────
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal", "Tumor"],
            yticklabels=["Normal", "Tumor"])
plt.title("Confusion Matrix", fontsize=16)
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("\nConfusion matrix saved!")

# ── 6. ROC CURVE ──────────────────────────────────────────
fpr, tpr, _ = roc_curve(all_labels, all_probs)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="blue", lw=2,
         label=f"ROC curve (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Pathology AI", fontsize=16)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
print("ROC curve saved!")
print("\nPhase 5 complete!")
