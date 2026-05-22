import os
import pydicom
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

IMG_DIR = "data/rsna-pneumonia-detection-challenge/stage_2_train_images"

dcm_file = os.path.join(IMG_DIR, os.listdir(IMG_DIR)[0])
dcm = pydicom.dcmread(dcm_file)
raw = dcm.pixel_array.astype(np.float32)
normalized = ((raw - raw.min()) / (raw.max() - raw.min()) * 255).astype(np.uint8)
img = np.array(Image.fromarray(normalized).resize((224, 224)))

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(img, cmap="gray")
axes[0].set_title("Original Image (224×224)", fontsize=13)
axes[0].axis("off")

axes[1].imshow(img, cmap="gray")
patch_size = 224 // 14
for i in range(1, 14):
    axes[1].axhline(i * patch_size, color="cyan", linewidth=0.7, alpha=0.8)
    axes[1].axvline(i * patch_size, color="cyan", linewidth=0.7, alpha=0.8)
axes[1].set_title("14×14 Grid → 196 Spatial Patches (LSTM Sequence)", fontsize=13)
axes[1].axis("off")

plt.suptitle("Block 5: How LSTM Reads the Image as a Sequence", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/slayt7_grid.png", dpi=150)
print("Kaydedildi: docs/slayt7_grid.png")
plt.show()
