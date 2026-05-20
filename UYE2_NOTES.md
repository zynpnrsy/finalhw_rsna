# Üye 2 — Teslim Notu

## Yapılanlar

### Dosya: `model.py`

Dört mimari blok implement edildi. Hepsi `FeatureExtractorModule` altında birleştirildi.

---

#### Block 1 — `ConvAutoencoder`

DICOM röntgen görüntüsündeki dedektör gürültüsünü bastırır ve görüntüyü sıkıştırır.

- **Encoder:** `[B, 1, 224, 224]` → `[B, 128, 28, 28]` (stride=2 ile 3 kez boyut küçültme)
- **Decoder:** `[B, 128, 28, 28]` → `[B, 1, 224, 224]` (yeniden yapılandırma — AE loss için)
- Eğitimde `reconstruction` çıktısı ile MSE kaybı hesaplanmalı, ardından encoder kısmı dondurulabilir.

#### Block 2 — `CNNFeatureExtractor`

AE encoder'ın latent haritasından yüksek seviyeli görsel öznitelikler çıkarır.

- **Girdi:** `[B, 128, 28, 28]`
- Conv (stride=2) → `[B, 256, 14, 14]`
- İçinde Block 3 ve Block 4 sıralı olarak uygulanır.

#### Block 3 — `ResidualBlock` (×2)

Derin ağda kaybolan gradyanı önleyen artık bağlantılar. CNN içinde 2 kez uygulanır.

- Boyut değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`

#### Block 4 — `ChannelAttention` (SE-Net tarzı)

Her öznitelik kanalının önemini öğrenir; zatürre patolojisine ilişkin kanalları ön plana çıkarır.

- Boyut değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`

---

### Ana Modül: `FeatureExtractorModule`

Tüm blokları sarar. Üye 3 ve Üye 4 sadece bu sınıfı import eder.

```python
from model import FeatureExtractorModule

extractor = FeatureExtractorModule(latent_channels=128, cnn_out_channels=256)
global_features, lstm_sequence, reconstruction = extractor(image_tensor)
```

**Çıktılar:**

| Değişken | Boyut | Alıcı |
|---|---|---|
| `global_features` | `[B, 256]` | Üye 4 — Dense/Classification Head |
| `lstm_sequence` | `[B, 196, 256]` | Üye 3 — LSTM girişi |
| `reconstruction` | `[B, 1, 224, 224]` | Eğitim döngüsü — AE loss (MSE) |

---

## Üye 3 Buradan Başlar

### Ne Alıyorsun

`dataloader.py`'deki `get_rsna_loaders()` fonksiyonu her batch'te şunu döndürür:

```python
image_tensor,    # [B, 1, 224, 224]  <- FeatureExtractorModule'e ver
sequence_tensor, # [B, 49, 1024]     <- artık kullanılmıyor, lstm_sequence'i kullan
label            # [B]
```

`FeatureExtractorModule`'u çalıştırdıktan sonra sana düşen `lstm_sequence`: `[B, 196, 256]`

- **Sequence length:** 196 (14×14 mekansal konum, görüntüyü soldan sağa/yukarıdan aşağıya tarayan sıra)
- **Feature size:** 256 (her konumun CNN+Attention öznitelik vektörü)

### Yapman Gerekenler

1. **LSTM / GRU bloğunu yaz** — girdi `[B, 196, 256]`, `batch_first=True` olarak kur.
2. **Son gizli durumu** (`hidden[-1]`) veya tüm sequence üzerinde attention uygulanmış çıktıyı al.
3. Çıktıyı `[B, hidden_size]` formatında Üye 4'e ilet.
4. Hyperparameter tuning ve regularization (Dropout, Weight Decay) senin sorumluluğunda.

### Minimal Başlangıç Şablonu

```python
import torch.nn as nn
from model import FeatureExtractorModule

class SequenceModule(nn.Module):
    def __init__(self, input_size=256, hidden_size=512, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False
        )

    def forward(self, lstm_sequence):
        # lstm_sequence: [B, 196, 256]
        output, (hn, _) = self.lstm(lstm_sequence)
        # Son katmanın gizli durumunu al: [B, hidden_size]
        return hn[-1]
```

### Mimari İçindeki Yerin

```
[Üye 1] DataLoader
    |
[Üye 2] FeatureExtractorModule  ->  lstm_sequence [B, 196, 256]
    |
[Üye 3] LSTM / GRU  ->  hidden state [B, hidden_size]       ← SEN BURADASIN
    |
[Üye 4] Dense Head  ->  logits [B, 2]
```
