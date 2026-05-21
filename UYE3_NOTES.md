# Üye 3 — Teslim Notu

## Yapılanlar

### `sequence_model.py`

**`SequenceModule`** — Block 5 (LSTM)

- Girdi: `lstm_sequence [B, 196, 256]` (Üye 2'den)
- Çıktı: `[B, hidden_size]`
- LSTM üstüne LayerNorm + Dropout uygulanıyor.
- `bidirectional=True` geçilirse çıktı boyutu `[B, hidden_size * 2]` olur.
- `output_size` attribute'u Üye 4'ün Dense Head boyutunu otomatik alması için mevcut.

**`HybridModel`** — Üye 2 + Üye 3 birleşik modül

Üye 4 sadece bunu import eder, Dense Head ekler.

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

| Çıktı | Boyut | Kullanım |
|---|---|---|
| `global_features` | `[B, 256]` | Opsiyonel — Dense Head'e eklenebilir |
| `sequence_features` | `[B, 512]` | Dense Head'in asıl girdisi |
| `reconstruction` | `[B, 1, 224, 224]` | AE MSE loss için |

### `tune.py` — Optuna Hyperparameter Tuning

Aranılan parametreler:

| Parametre | Aralık |
|---|---|
| `lstm_hidden_size` | 256, 512, 1024 |
| `lstm_num_layers` | 1 – 3 |
| `dropout` | 0.1 – 0.5 |
| `lr` | 1e-5 – 1e-3 (log) |
| `weight_decay` | 1e-5 – 1e-2 (log) |
| `lambda_ae` | 0.01 – 0.3 |
| `batch_size` | 16, 32, 64 |

Çalıştırmak için:
```bash
python tune.py
```
Dosyanın en altındaki `CSV_FILE` ve `IMG_DIR` değişkenlerini veri setinin gerçek yollarına göre güncelle.

---

## Üye 4 Buradan Başlar

### Ne Alıyorsun

```python
from sequence_model import HybridModel

model = HybridModel()
global_features, sequence_features, reconstruction = model(image_tensor)
```

- `sequence_features`: `[B, 512]` → Dense Head'e ver
- `reconstruction`: `[B, 1, 224, 224]` → MSE loss hesapla
- `model.sequence_module.output_size` → Dense Head'in `in_features` boyutunu buradan al

### Yapman Gerekenler

1. **Dense Classification Head** yaz — `nn.Linear(model.sequence_module.output_size, 2)`
2. **Training loop** — CrossEntropyLoss + `lambda_ae * MSELoss(recon, image_tensor)`
3. **Metrikler** — Accuracy, F1-Score, AUC-ROC; loss eğrilerini görselleştir
4. **Ablation Studies** — şu 4 varyantı eğit ve karşılaştır:

| Model | Değişiklik |
|---|---|
| Full | HybridModel olduğu gibi |
| No AE | `FeatureExtractorModule`'da `encoder` çıktısını doğrudan CNN'e ver, decoder'ı kapat |
| No LSTM | `sequence_features` yerine `global_features` kullan |
| No Attention | `model.feature_extractor.cnn.channel_attention`'ı identity ile değiştir |

5. Sonuçları `README.md`'deki TBD tablolarına doldur.

### En İyi Hiperparametreler

`tune.py` çalıştırıldıktan sonra çıkan değerleri `HybridModel(...)` ve optimizer argümanlarına geçir.

### Mimari İçindeki Yerin

```
[Üye 1] DataLoader  →  image_tensor [B, 1, 224, 224]
[Üye 2] AE + CNN + ResBlock + Attention  →  lstm_sequence [B, 196, 256]
[Üye 3] LSTM  →  sequence_features [B, 512]
[Üye 4] Dense Head  →  logits [B, 2]        ← SEN BURADASIN
```
