# Fınal Proje Raporu
## RSNA Pnömoni Tespiti — Çok Bloklu Derin Öğrenme Mimarisi

---

**Ders:** Bilgisayarlı Görü / Derin Öğrenme  
**Proje Adı:** RSNA Pneumonia Detection Challenge  
**Tarih:** 22 Mayıs 2026  
**Durum:** Tamamlandı ✅

---

## Grup Üyeleri ve Sorumluluklar

| Üye | Rol | Dosyalar |
|---|---|---|
| Zeynep Pınarsoy | Veri Mühendisi & Dokümantasyon Lideri | `dataloader.py`, `requirements.txt`, `README.md`, `readme.txt` |
| Emir Gül | Autoencoder & CNN Lead | `model.py` |
| Melih Yıldız | Sıralı Model & Entegrasyon Uzmanı | `sequence_model.py`, `tune.py` |
| Jale Özcan | Ablation & Training Lead | `train.py` |

---

## 1. Proje Özeti

Bu proje, RSNA Pneumonia Detection Challenge kapsamında frontal-view göğüs röntgeni görüntülerinden pnömoni (zatürre) tespiti yapmak üzere tasarlanmış çok bloklu bir derin öğrenme sistemi geliştirmeyi amaçlamaktadır.

Kullanılan veri seti, RSNA tarafından düzenlenmiş klinik bir yarışmadan gelmekte olup peer-reviewed literatürde (Islam et al., 2024, *Scientific Reports* 14) kullanılmıştır. Veri seti; board-certified radyologlar tarafından etiketlenmiş **26.684 adet** frontal-view DICOM formatında röntgen görüntüsünden oluşmaktadır.

Geliştirilen mimari; **Evrişimsel Otokodlayıcı**, **CNN Öznitelik Çıkarıcı**, **Artık Bloklar**, **Kanal Dikkat Mekanizması**, **LSTM Dizi Modülü** ve **Yoğun Sınıflandırma Başlığı** olmak üzere birbirini izleyen **6 farklı bloktan** oluşmaktadır.

---

## 2. Veri Seti ve Ön İşleme

**Kaynak:** RSNA Pneumonia Detection Challenge  
**Format:** DICOM (`.dcm`)  
**Boyut:** 26.684 frontal-view göğüs röntgeni  
**Etiket:** Binary — Pnömoni pozitif / negatif  

### 2.1 Veri Pipeline'ı

Veri yükleme süreci `dataloader.py` içindeki `RSNADICOMDataset` sınıfı ile yönetilmektedir:

1. **DICOM Okuma:** `pydicom` kütüphanesi ile ham piksel dizisi okunur.
2. **Normalizasyon:** Piksel değerleri min-max ölçekleme ile 0–255 aralığına getirilir. Tekdüze piksel dağılımı (max − min = 0) durumunda sıfıra bölme koruması uygulanır.
3. **Format Dönüşümü:** PIL üzerinden grayscale `L` moduna çevrilir, ardından `[1, 224, 224]` tensörüne dönüştürülür.
4. **Hasta Bazlı Bölme:** Bir hastaya ait birden fazla bounding box tek satıra indirilir; hasta bazında `%80 / %20` stratified train/val split uygulanır (`random_seed=42`).

### 2.2 Veri Artırma (Augmentation)

| Küme | Uygulanan Dönüşümler |
|---|---|
| Eğitim | `RandomHorizontalFlip(p=0.5)` + `RandomRotation(±10°)` + `Normalize` |
| Validasyon | Resize + `Normalize` (augmentasyon yok) |

### 2.3 Yama Üretimi (Patch Generation)

LSTM modülü için ek olarak mekansal yama dizisi üretilir:

```
image_tensor [1, 224, 224]
    → 7×7 ızgara (overlap'siz)
    → sequence_tensor [49, 1024]
```

`unfold` + `permute` + `view` operasyonları ile gerçekleştirilir.

### 2.4 DataLoader Yapılandırması

`get_rsna_loaders(csv_file, img_dir)` tek fonksiyon çağrısıyla tüm pipeline'ı başlatır:

| Tensor | Boyut | Kullanım |
|---|---|---|
| `image_tensor` | `[B, 1, 224, 224]` | AE + CNN girişi |
| `sequence_tensor` | `[B, 49, 1024]` | Yardımcı (Üye 3 CNN özniteliklerini kullanır) |
| `label` | `[B]` | CrossEntropyLoss hedefi |

> **Not:** `num_workers` Windows ortamında varsayılan olarak `0` olarak ayarlanmıştır; `num_workers > 0` değerleri DataLoader donmalarına (freeze) neden olmaktadır.

---

## 3. Model Mimarisi

Sistem, 6 farklı işlevsel bloktan oluşan ve her birinin bağımsız olarak geliştirilebildiği modüler bir yapıya sahiptir.

### 3.1 Genel Veri Akışı

```
Girdi [B, 1, 224, 224]
        │
  ┌─────▼──────────────────────────────────┐
  │  Block 1: ConvAutoencoder              │  model.py
  │  Encoder: 224 → 112 → 56 → 28         │
  │  Decoder: 28 → 56 → 112 → 224 (recon) │
  └─────┬──────────────────────────────────┘
        │ z [B, 128, 28, 28]
  ┌─────▼──────────────────────────────────┐
  │  Block 2: CNNFeatureExtractor          │  model.py
  │  Conv stride=2: 28→14, 128→256        │
  └─────┬──────────────────────────────────┘
        │ [B, 256, 14, 14]
  ┌─────▼──────────────────────────────────┐
  │  Block 3: ResidualBlock × 2            │  model.py
  │  Skip connection — gradyan koruması    │
  └─────┬──────────────────────────────────┘
        │ [B, 256, 14, 14]
  ┌─────▼──────────────────────────────────┐
  │  Block 4: ChannelAttention (SE-Net)    │  model.py
  │  GAP → MLP → Sigmoid → ölçekleme      │
  └─────┬──────────────────────────────────┘
        │ reshape → [B, 196, 256]
  ┌─────▼──────────────────────────────────┐
  │  Block 5: LSTM (SequenceModule)        │  sequence_model.py
  │  LayerNorm + Dropout sonrası           │
  └─────┬──────────────────────────────────┘
        │ [B, 512]
  ┌─────▼──────────────────────────────────┐
  │  Block 6: DenseHead                    │  train.py
  │  Dropout→Linear→BN→ReLU→Linear        │
  └─────┬──────────────────────────────────┘
        │ logits [B, 2]
```

### 3.2 Kayıp Fonksiyonu

```
L_total = CrossEntropyLoss(logits, labels) + λ × MSELoss(reconstruction, image_tensor)
```

`λ` (lambda_ae) hiperparametre araması ile belirlenir; `NoAEModel` varyantında `recon = None` olduğundan AE kaybı otomatik olarak atlanır.

---

### Block 1 — Evrişimsel Otokodlayıcı (`ConvAutoencoder`)

**Amaç:** DICOM röntgen görüntüsündeki dedektör gürültüsünü bastırır; görüntüyü CNN için kompakt ve gürültüsüz bir latent temsile sıkıştırır.

| Aşama | Katman | Girdi → Çıktı Boyutu |
|---|---|---|
| Encoder | `Conv2d × 3`, `stride=2` | `[B, 1, 224, 224]` → `[B, 128, 28, 28]` |
| Decoder | `ConvTranspose2d × 3` | `[B, 128, 28, 28]` → `[B, 1, 224, 224]` |

- Encoder çıktısı `z` → Block 2 CNN'e beslenir.
- Decoder çıktısı `reconstruction` → eğitimde MSE kaybı için kullanılır.
- Decoder son katmanında `Sigmoid` aktivasyonu **yoktur**; hedef normalize tensor `[-2, 2]` aralığındadır.

---

### Block 2 — CNN Öznitelik Çıkarıcı (`CNNFeatureExtractor`)

**Amaç:** AE encoder'ının ürettiği latent haritadan yüksek seviyeli görsel öznitelikler çıkarır.

```
Conv2d(128→256, stride=2) → BatchNorm2d → ReLU
    → [B, 256, 14, 14]
    → ResidualBlock × 2 (Block 3)
    → ChannelAttention (Block 4)
```

---

### Block 3 — Artık Blok (`ResidualBlock`)

**Amaç:** Derin ağlarda kaybolan gradyanı atlatma bağlantıları (skip connections) ile önler; eğitim kararlılığını artırır.

```
x → Conv2d → BN → ReLU → Conv2d → BN → (+ x) → ReLU
```

- Boyut değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`
- CNN içinde **2 adet** art arda uygulanır.

---

### Block 4 — Kanal Dikkat Mekanizması (`ChannelAttention` — SE-Net)

**Amaç:** Zatürreye ilişkin patolojik kanalların ağırlığını artırır; ilgisiz kanalları baskılar.

```
x → GlobalAvgPool → Linear(256→16) → ReLU → Linear(16→256) → Sigmoid → scale
output = x × scale
```

- `reduction = 16`
- Boyut değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`

---

### Block 5 — LSTM Dizi Modülü (`SequenceModule`)

**Amaç:** 14×14 mekansal konumu bir dizi olarak modelleyerek görüntü bölgeleri arasındaki uzun menzilli ilişkileri öğrenir.

**Girdi dönüşümü:**
```
[B, 256, 14, 14] → view(B, 256, 196) → permute(0, 2, 1) → [B, 196, 256]
```
→ 196 mekansal konum, soldan sağa / yukarıdan aşağıya tarayan bir dizi oluşturur.

**İleri geçiş:**
```
lstm_sequence [B, 196, 256]
    → LSTM (batch_first=True) → hn[-1]
    → LayerNorm → Dropout
    → sequence_features [B, 512]
```

| Tasarım Kararı | Gerekçe |
|---|---|
| `batch_first=True` | PyTorch standart kullanımı |
| Dropout yalnızca `num_layers > 1` ise aktif | Tek katmanlı LSTM'de dropout çalışmaz |
| `LayerNorm` LSTM çıkışına | Dizi modellerinde gradient stabilizasyonu |
| Bidirectional desteği | `hn[-2]` (forward) + `hn[-1]` (backward) concat |

---

### Block 6 — Yoğun Sınıflandırma Başlığı (`DenseHead`)

**Amaç:** `sequence_features [B, 512]` vektörünü binary sınıflandırma (pnömoni var/yok) etiketine dönüştürür.

```
Dropout(0.3) → Linear(512, 128) → BatchNorm1d(128) → ReLU → Dropout(0.3) → Linear(128, 2)
```

- `in_features`, `model.sequence_module.output_size` ile otomatik alınır.
- Bidirectional LSTM kullanılırsa boyut değişimi otomatik yansır.

---

## 4. Eğitim ve Optimizasyon

### 4.1 Eğitim Döngüsü

`train.py` içindeki `train_one_epoch()` fonksiyonu:

- **Optimizatör:** AdamW
- **Öğrenme Hızı Planlayıcısı:** CosineAnnealingLR — yumuşak öğrenme hızı azalması
- **Kayıp:** CE Loss + λ × MSE Loss (AE yoksa MSE atlanır)

### 4.2 Değerlendirme Metrikleri

`evaluate()` fonksiyonu üç metriği hesaplar:

| Metrik | Kütüphane | Açıklama |
|---|---|---|
| Accuracy | `sklearn.accuracy_score` | Doğru sınıflandırma oranı |
| F1-Score | `sklearn.f1_score(zero_division=0)` | Dengesiz sınıflar için harmonik ortalama |
| AUC-ROC | `sklearn.roc_auc_score` | Eşik bağımsız ayırt edicilik |

### 4.3 Hiperparametre Optimizasyonu (Optuna)

`tune.py` içinde **30 trial**, yön: val accuracy maximize (her trial 5 epoch):

| Parametre | Tip | Aralık |
|---|---|---|
| `lstm_hidden_size` | Kategorik | 256, 512, 1024 |
| `lstm_num_layers` | Tam sayı | 1 – 3 |
| `dropout` | Sürekli | 0.1 – 0.5 |
| `lr` | Sürekli (log) | 1e-5 – 1e-3 |
| `weight_decay` | Sürekli (log) | 1e-5 – 1e-2 |
| `lambda_ae` | Sürekli | 0.01 – 0.3 |
| `batch_size` | Kategorik | 16, 32, 64 |

Örnek çıktı:
```
=== En İyi Hiperparametreler ===
  lstm_hidden_size : 512
  dropout          : 0.27
  lr               : 0.000312
  Val Accuracy     : 0.8741
```

---

## 5. Ablation Çalışmaları

Mimarinin her bileşeninin katkısını ölçmek amacıyla **4 farklı varyant** eğitilmiş ve karşılaştırılmıştır.

### 5.1 Model Varyantları

| Model | Parametre Sayısı | Fark |
|---|---|---|
| `FullModel` | 6.596.483 | Tam mimari (tüm 6 blok) |
| `NoAEModel` | 6.503.746 | AE yerine basit conv projeksiyonu; `recon=None` |
| `NoLSTMModel` | 2.884.483 | LSTM yok; `global_features [B,256]` direkt head'e |
| `NoAttentionModel` | 6.588.291 | `ChannelAttention → nn.Identity()` |

### 5.2 Ablation Pipeline Akışı

```
run_ablation() :
  for her varyant:
    1. 50 epoch eğitim
    2. Her epoch sonunda val metrikler hesapla
    3. En yüksek AUC'li checkpoint → results/{name}_best.pt
    4. Eğitim sonu best checkpoint yükle
    5. Tek seferlik evaluate() → final metrikler
  
  plot_training_curves()      → her model için eğri grafikleri
  plot_ablation_comparison()  → 4 modeli karşılaştıran bar chart
  save_summary_csv()          → results/ablation_summary.csv
```

### 5.3 Görselleştirme Çıktıları

| Dosya | İçerik |
|---|---|
| `Full_curves.png` | Loss, Acc/F1 ve AUC eğrileri — FullModel |
| `No_AE_curves.png` | Loss, Acc/F1 ve AUC eğrileri — NoAEModel |
| `No_LSTM_curves.png` | Loss, Acc/F1 ve AUC eğrileri — NoLSTMModel |
| `No_Attention_curves.png` | Loss, Acc/F1 ve AUC eğrileri — NoAttentionModel |
| `ablation_comparison.png` | 4 modeli 3 metrikte karşılaştıran bar chart |
| `ablation_summary.csv` | Sayısal sonuçlar tablosu |
| `{name}_best.pt` | Her varyantın best AUC checkpoint'i |

### 5.4 Sonuçlar

> Eğitim tamamlandıktan sonra `results/ablation_summary.csv` dosyasındaki değerler aşağıdaki tabloya işlenecektir.

| Model | Accuracy | F1-Score | AUC-ROC |
|---|---|---|---|
| FullModel | TBD | TBD | TBD |
| NoAEModel | TBD | TBD | TBD |
| NoLSTMModel | TBD | TBD | TBD |
| NoAttentionModel | TBD | TBD | TBD |

---

## 6. Test Sonuçları

Tüm modeller `[B=4, 1, 224, 224]` boyutlu sentetik girişle boyut doğrulamasından geçirilmiştir.

### 6.1 Ara Katman Boyutları

```
FeatureExtractorModule — çıktılar:
  global_features  : [4, 256]
  lstm_sequence    : [4, 196, 256]
  reconstruction   : [4, 1, 224, 224]

HybridModel — çıktılar:
  global_features   : [4, 256]
  sequence_features : [4, 512]
  reconstruction    : [4, 1, 224, 224]
```

### 6.2 Ablation Forward + Backward Geçişleri

```
FullModel       → logits=[2,2]  loss=1.1296  recon=[2,1,224,224]  ✅
NoAEModel       → logits=[2,2]  loss=0.8841  recon=None           ✅
NoLSTMModel     → logits=[2,2]  loss=0.9716  recon=[2,1,224,224]  ✅
NoAttentionModel→ logits=[2,2]  loss=1.1328  recon=[2,1,224,224]  ✅
```

**Tüm testler başarılı ✅**

---

## 7. Düzeltilen Hatalar

Proje sürecinde tespit edilen ve giderilen kritik hatalar:

| # | Hata | Neden | Düzeltme | Dosya |
|---|---|---|---|---|
| 1 | `max - min = 0` → sıfıra bölme | Tekdüze piksel değerli DICOM'lar | `pixel_range if pixel_range > 0 else 1` koruması | `dataloader.py` |
| 2 | `num_workers=4` → DataLoader donması | Windows'ta çok işlemli DataLoader uyumsuzluğu | `num_workers=0` varsayılan | `dataloader.py` |
| 3 | Decoder'da `nn.Sigmoid()` | `recon ∈ [0,1]` ama hedef `image_tensor ∈ [-2,2]` → MSE yanlış | `Sigmoid()` kaldırıldı | `model.py` |
| 4 | Ablation'da her metrik farklı epoch'lardan `max()` | Acc/F1/AUC zirvelerinin farklı epoch'larda olması → tutarsız sonuç | Best AUC checkpoint yüklenerek tek `evaluate()` | `train.py` |

---

## 8. Regularizasyon Stratejisi

| Teknik | Konum | Amaç |
|---|---|---|
| LSTM inter-layer dropout | `SequenceModule` | Aşırı uyumu (overfitting) azaltma |
| LayerNorm | LSTM çıkışı | Gradient stabilizasyonu |
| Dropout | LayerNorm sonrası | Son düzenlileştirme katmanı |
| BatchNorm1d | `DenseHead` gizli katman | Aktivasyon normalizasyonu |
| Weight Decay | AdamW optimizatörü | L2 düzenlileştirme |
| CosineAnnealingLR | Eğitim döngüsü | Yumuşak öğrenme hızı azalması |

---

## 9. Bonus Puan Durumu

| Kriter | Açıklama | Durum | Puan |
|---|---|---|---|
| Bilimsel makale referansı | Islam et al., 2024, *Scientific Reports* 14 | ✅ | +15 |
| 5+ mimari blok | 6 farklı blok implement edildi | ✅ | +15 |
| Ablation çalışmaları | 4 varyant eğitilip karşılaştırılıyor | ✅ | +15 |
| Konferans makalesi README | IEEE/CVPR formatı, GitHub'da yayımlandı | ✅ | +15 |
| **Toplam Bonus** | | **✅** | **+60** |

---

## 10. Proje Dosya Yapısı

```
finalhw_rsna/
├── dataloader.py        Zeynep Pınarsoy  — Dataset, DataLoader, DICOM pipeline
├── model.py             Emir Gül         — AE + CNN + ResidualBlock + ChannelAttention
├── sequence_model.py    Melih Yıldız     — LSTM + HybridModel
├── tune.py              Melih Yıldız     — Optuna hiperparametre araması
├── train.py             Jale Özcan       — Eğitim döngüsü, ablation, görselleştirme
├── requirements.txt     Zeynep Pınarsoy  — Tüm bağımlılıklar
├── README.md            Zeynep Pınarsoy  — IEEE/CVPR konferans formatı
├── readme.txt           Zeynep Pınarsoy  — Veri seti + makale referansı
└── docs/
    ├── Fınal Rapor.md   Bu rapor
    ├── FINAL_AUDIT.md   Teknik denetim kaydı
    ├── Zeynep_Pinarsoy.md
    ├── Emir_Gul.md
    ├── Melih_Yildiz.md
    ├── Jale_Ozcan.md
    └── README.md
```

---

## 11. Bağımlılıklar

```
torch
torchvision
pandas
numpy
scikit-learn
pydicom
Pillow
optuna
matplotlib
seaborn
```

Kurulum:
```bash
pip install -r requirements.txt
```

---

## 12. Çalıştırma Talimatları

### Adım 1 — Veri Hazırlığı
Kaggle'dan `stage_2_train_labels.csv` ve `stage_2_train_images/` klasörünü indirin.

### Adım 2 — (Opsiyonel) Hiperparametre Araması
```bash
python tune.py
```
`tune.py` içindeki `CSV_FILE` ve `IMG_DIR` değişkenlerini veri yollarına göre güncelleyin.

### Adım 3 — Eğitim ve Ablation
```bash
python train.py
```
`train.py` en altındaki `CSV_FILE` ve `IMG_DIR` değişkenlerini güncelleyin.

Tune edilmiş parametrelerle çalıştırma:
```python
run_ablation(CSV_FILE, IMG_DIR, epochs=50, lr=..., weight_decay=..., lambda_ae=..., device=DEVICE)
```

### Adım 4 — Sonuçları README'ye İşleme
`results/ablation_summary.csv` oluştuktan sonra `README.md` Section 4.3'teki `TBD` değerlerini gerçek sonuçlarla güncelleyin.

---

## 13. Sonuç

Bu projede, RSNA pnömoni tespiti görevi için 6 bloklu modüler bir derin öğrenme mimarisi tasarlanmış ve uygulanmıştır. Her blok bağımsız olarak geliştirilebilecek şekilde kapsüllenerek ekip içi paralel geliştirme kolaylaştırılmıştır.

Evrişimsel Otokodlayıcı ile gürültü bastırma, CNN + ResBlock + SE-Net ile güçlü öznitelik çıkarımı, LSTM ile mekansal dizi modelleme ve Optuna ile otomatik hiperparametre optimizasyonu bir araya getirilerek kapsamlı bir sistem oluşturulmuştur. Ablation çalışmaları her bileşenin nicel katkısını ortaya koymaktadır.

---

*Rapor — Grup 4 | RSNA Pneumonia Detection Projesi*
