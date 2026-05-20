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
    """
    RSNA Pneumonia Detection Challenge için Özel PyTorch Dataset Sınıfı.
    Görüntüleri DICOM (.dcm) formatından okur, ön işleme tabi tutar ve 
    hem Autoencoder hem de CNN+LSTM mimarilerine uygun formatta sunar.
    """
    def __init__(self, csv_file, img_dir, transform=None, patch_size=7, is_train=True, split_ratio=0.2, random_seed=42):
        """
        Args:
            csv_file (string): 'stage_2_train_labels.csv' dosyasının yolu.
            img_dir (string): DICOM (.dcm) dosyalarının bulunduğu klasör.
            transform (callable, optional): Görüntü augmentasyon/normalizasyon işlemleri.
            patch_size (int): Görüntünün bölüneceği grid boyutu (Örn: 7x7=49 yama).
            is_train (bool): Train veya Validation seti oluşturmak için anahtar.
            split_ratio (float): Validation setine ayrılacak oran.
            random_seed (int): Tekrarlanabilirlik için rassallık tohumu.
        """
        self.img_dir = img_dir
        self.patch_size = patch_size
        
        # 1. Veriyi Oku ve Tekilleştir (Bir hastanın birden fazla bounding box'ı olabilir)
        df = pd.read_csv(csv_file)
        
        # Hasta bazında gruplayarak Target bilgisini koru (Zatürre varsa en az bir satırda Target=1'dir)
        patient_df = df.groupby('patientId')['Target'].max().reset_index()
        
        # 2. Train / Validation Split (Stratified: Sınıf dağılımını koruyarak adil bölme)
        train_patients, val_patients = train_test_split(
            patient_df, 
            test_size=split_ratio, 
            stratify=patient_df['Target'], 
            random_state=random_seed
        )
        
        # Aktif moda göre ilgili hasta listesini seç
        self.active_df = train_patients.reset_index(drop=True) if is_train else val_patients.reset_index(drop=True)
        
        # 3. Augmentasyon ve Dönüşüm Stratejisi
        if transform:
            self.transform = transform
        else:
            if is_train:
                # Eğitim için veri çeşitlendirme (Robust bir model için)
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(p=0.5), # Akciğer simetrisine uygun hafif çevirme
                    transforms.RandomRotation(degrees=10),   # Çekim açısı kaymaları için hafif döndürme
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485], std=[0.229]) # Medikal gri tonlama standardı
                ])
            else:
                # Doğrulama/Test için saf dönüşüm
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485], std=[0.229])
                ])

    def __len__(self):
        return len(self.active_df)

    def __getitem__(self, idx):
        # 1. Hasta ID ve Etiket Bilgisini Çek
        patient_id = self.active_df.iloc[idx]['patientId']
        label = int(self.active_df.iloc[idx]['Target'])
        
        # 2. DICOM Görüntüsünü Yükle
        img_path = os.path.join(self.img_dir, f"{patient_id}.dcm")
        try:
            dcm_data = pydicom.dcmread(img_path)
            image = dcm_data.pixel_array
        except Exception as e:
            raise FileNotFoundError(f"Hata: {img_path} dosyası okunamadı veya bozuk. {e}")
            
        # 3. Normalizasyon ve PIL Dönüşümü (DICOM pikselleri genellikle 12-bit veya 16-bit'tir)
        # Pikselleri 0-255 arasına ölçekleyip 8-bit uint8 formatına getiriyoruz
        image = ((image - image.min()) / (image.max() - image.min()) * 255.0).astype(np.uint8)
        image = Image.fromarray(image).convert('L') # Grayscale (Gri Tonlama)
        
        # Transforms uygulanması -> Çıktı: [1, 224, 224]
        image_tensor = self.transform(image)
        
        # 4. ÜYE 3 İÇİN SİHİRLİ ADIM: Görüntüyü Mekansal Yamalara (Spatial Patches) Bölme
        channels, height, width = image_tensor.shape
        patch_h, patch_w = height // self.patch_size, width // self.patch_size
        
        # Pytorch unfold fonksiyonu ile kayan pencere mantığında görüntüyü 7x7 parçaya ayırıyoruz
        patches = image_tensor.unfold(1, patch_h, patch_h).unfold(2, patch_w, patch_w)
        
        # Boyutları düzleştirme ve sıralı (Sequence) hale getirme
        # Hedeflenen Şekil: [Patch_Count (Sequence Length), Channel * Patch_H * Patch_W]
        patches = patches.contiguous().view(channels, self.patch_size * self.patch_size, patch_h, patch_w)
        sequence_tensor = patches.permute(1, 0, 2, 3).contiguous().view(self.patch_size * self.patch_size, -1)
        
        # image_tensor: [1, 224, 224] -> Autoencoder ve Evrişimli katmanlar için
        # sequence_tensor: [49, 1024] -> LSTM ve Attention katmanları için
        return image_tensor, sequence_tensor, torch.tensor(label, dtype=torch.long)

def get_rsna_loaders(csv_file, img_dir, batch_size=32, patch_size=7, split_ratio=0.2, num_workers=4):
    """
    Tüm ekibin projenin her aşamasında çağıracağı ana fonksiyon.
    Eğitim ve Doğrulama DataLoader nesnelerini oluşturur ve döndürür.
    """
    train_dataset = RSNADICOMDataset(
        csv_file=csv_file,
        img_dir=img_dir,
        patch_size=patch_size,
        is_train=True,
        split_ratio=split_ratio
    )
    
    val_dataset = RSNADICOMDataset(
        csv_file=csv_file,
        img_dir=img_dir,
        patch_size=patch_size,
        is_train=False,
        split_ratio=split_ratio
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader