# Bireysel Katkı Raporu

**Ad Soyad:** Melih Yıldız  
**Rol:** Sıralı Model & Entegrasyon Uzmanı  
**Proje:** RSNA Pneumonia Detection — Çok Bloklu Derin Öğrenme Mimarisi  
**Tarih:** 22 Mayıs 2026  

---

## 1. Genel Sorumluluk Alanı

Bu projede LSTM tabanlı dizi modülünün geliştirilmesi, Üye 2'nin öznitelik çıkarım modülüyle entegrasyonu ve Optuna ile otomatik hiperparametre optimizasyonunun kurulması benim sorumluluğumdaydı. `sequence_model.py` ve `tune.py` dosyalarını geliştirdim.

---

## 2. Geliştirilen Bileşenler

### 2.1 Block 5 — `SequenceModule` (LSTM)

**Amaç:** Üye 2'nin `FeatureExtractorModule`'ünün ürettiği `lstm_sequence [B, 196, 256]` tensörünü bir mekansal dizi olarak modellemek. 14×14 = 196 mekansal konum, görüntüyü soldan sağa / yukarıdan aşağıya tararken bölgeler arasındaki uzun menzilli bağımlılıkları öğrenmek için LSTM'e beslenir.

**İleri geçiş akışı:**

```
lstm_sequence [B, 196, 256]
    → LSTM(input_size=256, hidden_size=512, batch_first=True)
    → son gizli durum hn[-1] veya bidirectional concat
    → LayerNorm
    → Dropout
    → sequence_features [B, 512]
```

**Tasarım kararları:**

| Karar | Gerekçe |
|---|---|
| `batch_first=True` | PyTorch standart kullanımı; `[B, seq, feature]` formatı |
| Dropout yalnızca `num_layers > 1` ise aktif | Tek katmanlı LSTM'de PyTorch dropout argümanı çalışmaz |
| `LayerNorm` LSTM çıkışına | Dizi modellerinde gradient stabilizasyonu sağlar |
| Dropout sonrası `LayerNorm` | Son regularizasyon katmanı |
| `output_size` özelliği | Dense Head'in boyutunu otomatik almak için |

**Bidirectional LSTM desteği:**

```python
# Tek yönlü
hidden = hn[-1]                             # [B, hidden_size]

# Çift yönlü
hidden = torch.cat([hn[-2], hn[-1]], dim=1) # forward + backward son katman
                                             # [B, hidden_size × 2]
```

`output_size = hidden_size × (2 if bidirectional else 1)` olarak hesaplanır ve Üye 4'ün `DenseHead`'i bu değeri otomatik alır; bidirectional değiştirildiğinde boyut uyumsuzluğu oluşmaz.

---

### 2.2 `HybridModel` — Entegrasyon Modülü

**Amaç:** Üye 2'nin `FeatureExtractorModule` ile `SequenceModule`'ü tek bir sınıf altında birleştirmek. Üye 4 bu sınıfı import ederek üzerine `DenseHead` ekler.

```python
from sequence_model import HybridModel

model = HybridModel(
    latent_channels=128,
    cnn_out_channels=256,
    lstm_hidden_size=512,
    lstm_num_layers=2,
    dropout=0.3,
)
global_features, sequence_features, reconstruction = model(image_tensor)
```

| Çıktı | Boyut | Alıcı |
|---|---|---|
| `global_features` | `[B, 256]` | Üye 4 — opsiyonel |
| `sequence_features` | `[B, 512]` | Üye 4 — `DenseHead` asıl girdisi |
| `reconstruction` | `[B, 1, 224, 224]` | Üye 4 — AE MSE loss |

---

### 2.3 `tune.py` — Optuna Hiperparametre Optimizasyonu

**Amaç:** Modelin performansını manuel deneme yanılma yerine sistematik Bayesci optimizasyon ile maksimize etmek.

**Yapılandırma:**
- **30 trial**, her trial **5 epoch** eğitim
- **Yön:** val accuracy maximize
- **Sampler:** Optuna varsayılanı (TPE — Tree-structured Parzen Estimator)

**Aranan parametre uzayı:**

| Parametre | Tip | Aralık | Gerekçe |
|---|---|---|---|
| `lstm_hidden_size` | Kategorik | 256, 512, 1024 | Güç-of-2 değerler GPU bellek hizalaması için |
| `lstm_num_layers` | Tam sayı | 1 – 3 | Derin LSTM fazla parametre → overfitting riski |
| `dropout` | Sürekli | 0.1 – 0.5 | Güçlü regularizasyon aralığı |
| `lr` | Sürekli (log) | 1e-5 – 1e-3 | Log ölçek: küçük ve büyük değerleri eşit örnekler |
| `weight_decay` | Sürekli (log) | 1e-5 – 1e-2 | L2 regularizasyon kuvveti |
| `lambda_ae` | Sürekli | 0.01 – 0.3 | AE kaybının sınıflandırma kaybına oranı |
| `batch_size` | Kategorik | 16, 32, 64 | Hafıza ve gradyan gürültüsü dengesi |

**Çalıştırma:**

```bash
python tune.py
# tune.py içindeki CSV_FILE ve IMG_DIR değişkenlerini güncelleyin
```

**Örnek çıktı:**

```
=== En İyi Hiperparametreler ===
  lstm_hidden_size : 512
  lstm_num_layers  : 2
  dropout          : 0.27
  lr               : 0.000312
  weight_decay     : 0.000041
  lambda_ae        : 0.12
  batch_size       : 32
  Val Accuracy     : 0.8741
```

---

## 3. Regularizasyon Stratejisi

Modelin genellenebilirliğini artırmak için birden fazla regularizasyon tekniği bir arada uygulanmıştır:

| Teknik | Konum | Etki |
|---|---|---|
| LSTM inter-layer dropout | `SequenceModule` içi | Katmanlar arası aşırı uyumu önler |
| `LayerNorm` | LSTM çıkışı | Gradient patlaması/kaybını önler |
| `Dropout` | `LayerNorm` sonrası | Son regularizasyon noktası |
| `Weight Decay` | AdamW optimizatörü | L2 ceza terimi |
| `CosineAnnealingLR` | Eğitim döngüsü (Üye 4) | Öğrenme hızı yumuşak azalması |

---

## 4. Diğer Üyelerle Arayüz

- **Üye 2'den alınan:** `lstm_sequence [B, 196, 256]` (FeatureExtractorModule çıktısı)
- **Üye 4'e sağlanan:** `sequence_features [B, 512]` (DenseHead girişi), `reconstruction [B, 1, 224, 224]`, `output_size` özelliği
- `HybridModel.sequence_module.output_size` → Üye 4 bu değeri okuyarak `DenseHead`'i otomatik boyutlandırır.

---

## 5. Boyut Doğrulama Testleri

`[B=4, 1, 224, 224]` boyutlu sentetik girişle yapılan testler:

```
HybridModel çıktıları:
  global_features   : [4, 256]         ✅
  sequence_features : [4, 512]         ✅
  reconstruction    : [4, 1, 224, 224] ✅
```

---

## 6. Sonuç

Bu projede üstlendiğim LSTM dizi modülü ve Optuna tabanlı hiperparametre optimizasyonu, mimarinin mekansal bağımlılık öğrenme kapasitesini ve hiperparametre seçimindeki sistematikliği sağlamaktadır. `HybridModel` entegrasyon sınıfı, Üye 2 ve Üye 4 arasındaki veri akışını arayüz bazında temiz tutarak bağımlılıkları en aza indirmiştir.
