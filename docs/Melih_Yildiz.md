# Melih Yıldız — Üye 3
## Sıralı Model & Entegrasyon Uzmanı

---

## Katkılar

### `sequence_model.py`

---

### Block 5 — `SequenceModule` (LSTM)

Üye 2'den gelen `lstm_sequence [B, 196, 256]` üzerinde mekansal dizi modellemesi yapar.

**Tasarım kararları:**

| Parametre | Değer | Gerekçe |
|---|---|---|
| `batch_first=True` | — | PyTorch standart kullanımı |
| `dropout` | Sadece `num_layers > 1` ise aktif | Tek katmanda LSTM dropout çalışmaz |
| `LayerNorm` | LSTM çıkışına | Dizi modellerinde gradient stabilizasyonu |
| `Dropout` | LayerNorm sonrası | Son regularization katmanı |
| `output_size` attribute | `hidden_size × (2 if bidirectional else 1)` | Dense Head boyutunu otomatik alır |

**Bidirectional desteği:**
```python
hidden = torch.cat([hn[-2], hn[-1]], dim=1)  # forward + backward son katman
```

**Forward akışı:**
```
lstm_sequence [B, 196, 256]
    → LSTM → hn[-1] [B, 512]
    → LayerNorm → Dropout
    → sequence_features [B, 512]
```

---

### `HybridModel`

Üye 2'nin `FeatureExtractorModule` ile `SequenceModule`'u birleştiren entegrasyon modülü. Üye 4 bu sınıfı import eder.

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
| `global_features` | `[B, 256]` | Üye 4 (opsiyonel) |
| `sequence_features` | `[B, 512]` | Üye 4 — Dense Head asıl girdisi |
| `reconstruction` | `[B, 1, 224, 224]` | Üye 4 — AE MSE loss |

---

### `tune.py` — Optuna Hyperparameter Tuning

30 trial, yön: val accuracy maximize. Her trial 5 epoch eğitir.

**Aranan parametre uzayı:**

| Parametre | Tip | Aralık |
|---|---|---|
| `lstm_hidden_size` | categorical | 256, 512, 1024 |
| `lstm_num_layers` | int | 1 – 3 |
| `dropout` | float | 0.1 – 0.5 |
| `lr` | float (log) | 1e-5 – 1e-3 |
| `weight_decay` | float (log) | 1e-5 – 1e-2 |
| `lambda_ae` | float | 0.01 – 0.3 |
| `batch_size` | categorical | 16, 32, 64 |

**Çalıştırma:**
```bash
python tune.py
```
`tune.py` içindeki `CSV_FILE` ve `IMG_DIR` değişkenlerini veri yollarına göre güncelle.

**Çıktı:**
```
=== En İyi Hiperparametreler ===
  lstm_hidden_size: 512
  dropout: 0.27
  lr: 0.000312
  ...
  Val Accuracy: 0.8741
```

---

### Regularization Stratejisi

| Teknik | Nerede | Etki |
|---|---|---|
| LSTM inter-layer dropout | `SequenceModule` | Overfitting azaltma |
| LayerNorm | LSTM çıkışı | Gradient stabilizasyonu |
| Dropout | LayerNorm sonrası | Son regularization |
| Weight Decay | AdamW optimizatörü | L2 regularization |
| CosineAnnealingLR | Training loop | Smooth learning rate decay |
