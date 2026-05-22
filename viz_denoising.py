import torch
import matplotlib.pyplot as plt
from train import FullModel
from dataloader import get_rsna_loaders

CSV_FILE = "data/rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"
IMG_DIR = "data/rsna-pneumonia-detection-challenge/stage_2_train_images"
CHECKPOINT = "results/Full_best.pt"

model = FullModel()
model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
model.eval()

loader, _ = get_rsna_loaders(CSV_FILE, IMG_DIR, batch_size=1)
image_tensor, _, label = next(iter(loader))

with torch.no_grad():
    _, recon = model(image_tensor)

orig = image_tensor[0, 0].numpy()
rec = recon[0, 0].numpy()
label_text = "Pneumonia" if label.item() == 1 else "Normal"

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(orig, cmap="gray")
axes[0].set_title(f"Original X-Ray ({label_text})", fontsize=13)
axes[0].axis("off")
axes[1].imshow(rec, cmap="gray")
axes[1].set_title("Autoencoder Output (Denoised)", fontsize=13)
axes[1].axis("off")
plt.suptitle("Block 1: Convolutional Autoencoder — Denoising", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/slayt5_denoising.png", dpi=150)
print("Kaydedildi: docs/slayt5_denoising.png")
plt.show()
