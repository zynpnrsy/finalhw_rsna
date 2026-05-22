import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from train import FullModel
from dataloader import get_rsna_loaders

CSV_FILE = "data/rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"
IMG_DIR = "data/rsna-pneumonia-detection-challenge/stage_2_train_images"
CHECKPOINT = "results/Full_best.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = FullModel().to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
model.eval()

_, val_loader = get_rsna_loaders(CSV_FILE, IMG_DIR)

all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for image_tensor, _, labels in val_loader:
        image_tensor = image_tensor.to(DEVICE)
        logits, _ = model(image_tensor)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Pneumonia"])

fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap="Blues", ax=ax, colorbar=False)
ax.set_title("Confusion Matrix — Full Model", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/slayt9_confusion_matrix.png", dpi=150)
print("Kaydedildi: docs/slayt9_confusion_matrix.png")
plt.show()
