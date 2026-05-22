import os
import pydicom
import numpy as np
import matplotlib.pyplot as plt

IMG_DIR = "data/rsna-pneumonia-detection-challenge/stage_2_train_images"

dcm_file = os.path.join(IMG_DIR, os.listdir(IMG_DIR)[0])
dcm = pydicom.dcmread(dcm_file)
raw = dcm.pixel_array.astype(np.float32)
normalized = ((raw - raw.min()) / (raw.max() - raw.min()) * 255).astype(np.uint8)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(raw, cmap="gray")
axes[0].set_title("Original (Raw DICOM)", fontsize=14)
axes[0].axis("off")
axes[1].imshow(normalized, cmap="gray")
axes[1].set_title("Normalized (0-255)", fontsize=14)
axes[1].axis("off")
plt.suptitle("Dataset Preprocessing — Normalization", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/slayt3_normalization.png", dpi=150)
print("Kaydedildi: docs/slayt3_normalization.png")
plt.show()
