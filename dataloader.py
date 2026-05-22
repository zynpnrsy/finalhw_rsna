import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pydicom
from PIL import Image
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split

class RSNADICOMDataset(Dataset):
    """Custom Dataset for RSNA Pneumonia Detection Challenge."""
    
    def __init__(self, csv_file, img_dir, transform=None, patch_size=7, is_train=True, split_ratio=0.2, random_seed=42, max_samples=None):
        self.img_dir = img_dir
        self.patch_size = patch_size

        df = pd.read_csv(csv_file)
        patient_df = df.groupby('patientId')['Target'].max().reset_index()

        if max_samples is not None:
            patient_df = patient_df.sample(n=min(max_samples, len(patient_df)), random_state=random_seed).reset_index(drop=True)

        train_patients, val_patients = train_test_split(
            patient_df,
            test_size=split_ratio,
            stratify=patient_df['Target'],
            random_state=random_seed
        )

        self.active_df = train_patients.reset_index(drop=True) if is_train else val_patients.reset_index(drop=True)
        
        if transform:
            self.transform = transform
        else:
            if is_train:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485], std=[0.229])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485], std=[0.229])
                ])

    def __len__(self):
        return len(self.active_df)

    def __getitem__(self, idx):
        patient_id = self.active_df.iloc[idx]['patientId']
        label = int(self.active_df.iloc[idx]['Target'])
        
        img_path = os.path.join(self.img_dir, f"{patient_id}.dcm")
        try:
            dcm_data = pydicom.dcmread(img_path)
            image = dcm_data.pixel_array
        except Exception as e:
            raise FileNotFoundError(f"Failed to read DICOM image at {img_path}: {e}")
            
        pixel_range = image.max() - image.min()
        image = ((image - image.min()) / (pixel_range if pixel_range > 0 else 1) * 255.0).astype(np.uint8)
        image = Image.fromarray(image).convert('L')
        
        image_tensor = self.transform(image)
        
        channels, height, width = image_tensor.shape
        patch_h, patch_w = height // self.patch_size, width // self.patch_size
        
        patches = image_tensor.unfold(1, patch_h, patch_h).unfold(2, patch_w, patch_w)
        patches = patches.contiguous().view(channels, self.patch_size * self.patch_size, patch_h, patch_w)
        sequence_tensor = patches.permute(1, 0, 2, 3).contiguous().view(self.patch_size * self.patch_size, -1)
        
        return image_tensor, sequence_tensor, torch.tensor(label, dtype=torch.long)

def get_rsna_loaders(csv_file, img_dir, batch_size=32, patch_size=7, split_ratio=0.2, num_workers=0, max_samples=None):
    train_dataset = RSNADICOMDataset(
        csv_file=csv_file,
        img_dir=img_dir,
        patch_size=patch_size,
        is_train=True,
        split_ratio=split_ratio,
        max_samples=max_samples,
    )

    val_dataset = RSNADICOMDataset(
        csv_file=csv_file,
        img_dir=img_dir,
        patch_size=patch_size,
        is_train=False,
        split_ratio=split_ratio,
        max_samples=max_samples,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader