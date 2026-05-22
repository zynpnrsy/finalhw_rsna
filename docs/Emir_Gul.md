# Emir Gül — Üye 2
## Autoencoder & CNN Lead

---

## Katkılar

### `model.py`

Dört mimari blok implement edildi. Tümü `FeatureExtractorModule` altında birleştirildi.

---

### Block 1 — `ConvAutoencoder`

DICOM röntgen görüntüsündeki dedektör gürültüsünü bastırır; görüntüyü CNN için temiz bir latent temsile sıkıştırır.

| Aşama | Katman | Girdi → Çıktı |
|---|---|---|
| Encoder | Conv2d ×3, stride=2 | `[B,1,224,224]` → `[B,128,28,28]` |
| Decoder | ConvTranspose2d ×3 | `[B,128,28,28]` → `[B,1,224,224]` |

- Encoder çıktısı `z` CNN'e beslenir
- Decoder çıktısı `reconstruction` eğitim sırasında MSE kaybı için kullanılır

**Önemli:** Decoder son katmanında `Sigmoid()` bulunmaz — hedef normalize tensor [-2, 2] aralığındadır, [0,1] kısıtlaması yanlış olurdu.

---

### Block 2 — `CNNFeatureExtractor`

AE encoder'ın latent haritasından yüksek seviyeli görsel öznitelikler çıkarır.

- `Conv2d(128→256, stride=2)` + `BatchNorm` + `ReLU` → `[B, 256, 14, 14]`
- İçinde Block 3 (ResidualBlock) ve Block 4 (ChannelAttention) sıralı uygulanır

---

### Block 3 — `ResidualBlock` (×2)

Derin ağda kaybolan gradyanı önleyen artık bağlantılar.

```
x → Conv → BN → ReLU → Conv → BN → (+x) → ReLU
```

- Boyut değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`
- 2 adet art arda uygulanır

---

### Block 4 — `ChannelAttention` (SE-Net)

Her öznitelik kanalının önemini öğrenir; zatürre patolojisine ilişkin kanalları ön plana çıkarır.

```
x → GAP → Linear(256→16) → ReLU → Linear(16→256) → Sigmoid → scale → x * scale
```

- `reduction=16`
- Boyut değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`

---

### `FeatureExtractorModule` — Ana Arayüz

Tüm blokları saran, diğer üyelerin import ettiği ana modül.

```python
from model import FeatureExtractorModule

extractor = FeatureExtractorModule(latent_channels=128, cnn_out_channels=256)
global_features, lstm_sequence, reconstruction = extractor(image_tensor)
```

| Çıktı | Boyut | Alıcı |
|---|---|---|
| `global_features` | `[B, 256]` | Üye 4 (opsiyonel) |
| `lstm_sequence` | `[B, 196, 256]` | Üye 3 — LSTM girişi |
| `reconstruction` | `[B, 1, 224, 224]` | Üye 4 — AE MSE loss |

**Sequence mantığı:** `[B, 256, 14, 14]` → `view(B, 256, 196)` → `permute(0,2,1)` → `[B, 196, 256]`
14×14=196 mekansal konum, görüntüyü soldan sağa / yukarıdan aşağıya tarayan bir dizi oluşturur.

---

## Düzeltilen Bug

| Bug | Neden | Düzeltme |
|---|---|---|
| Decoder'da `nn.Sigmoid()` | recon [0,1] ama image_tensor normalize ([-2,2]) → MSE yanlış hedef öğrenir | `Sigmoid()` kaldırıldı |
