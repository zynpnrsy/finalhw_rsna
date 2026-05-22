# Jale Özcan — Üye 4
## Ablation & Training Lead

---

## Katkılar

### `train.py`

---

### Block 6 — `DenseHead`

Üye 3'ten gelen `sequence_features [B, 512]` üzerinden binary sınıflandırma yapar.

```
Dropout(0.3) → Linear(512, 128) → BatchNorm1d(128) → ReLU → Dropout(0.3) → Linear(128, 2)
```

- `in_features` parametresi `model.sequence_module.output_size` ile otomatik alınır
- Bidirectional LSTM kullanılırsa boyut değişimi otomatik yansır

---

### Training Loop

**`train_one_epoch()`**

```
L_total = CrossEntropyLoss(logits, labels) + λ × MSELoss(recon, image_tensor)
```

- `recon=None` olduğunda (NoAEModel) AE loss otomatik atlanır
- AdamW + CosineAnnealingLR

**`evaluate()`**

Val loader üzerinde üç metrik hesaplanır:

| Metrik | Hesaplama |
|---|---|
| Accuracy | `sklearn.accuracy_score` |
| F1-Score | `sklearn.f1_score(zero_division=0)` |
| AUC-ROC | `sklearn.roc_auc_score` |

---

### Ablation Studies — 4 Varyant

| Model | Parametre | Fark |
|---|---|---|
| `FullModel` | 6,596,483 | AE + CNN + ResBlock + Attention + LSTM + Dense |
| `NoAEModel` | 6,503,746 | AE yerine basit conv projeksiyon, `recon=None` |
| `NoLSTMModel` | 2,884,483 | LSTM yok, `global_features [B,256]` direkt head'e |
| `NoAttentionModel` | 6,588,291 | `ChannelAttention → nn.Identity()` |

**`run_ablation()` akışı:**

1. Her varyant sırayla eğitilir (50 epoch)
2. Her epoch sonunda val metrikler hesaplanır
3. En yüksek AUC'li checkpoint `results/{name}_best.pt` olarak kaydedilir
4. Eğitim biter bitmez best checkpoint yüklenir, final metrikler **tek seferlik** `evaluate()` ile ölçülür (bağımsız max almaz)
5. `plot_training_curves()` → her model için loss + Accuracy/F1 + AUC eğrileri
6. `plot_ablation_comparison()` → 4 modeli karşılaştıran bar chart
7. `save_summary_csv()` → `results/ablation_summary.csv`

---

### Görselleştirme Çıktıları (`results/` klasörü)

| Dosya | İçerik |
|---|---|
| `Full_curves.png` | Training loss, val Acc/F1, val AUC eğrileri |
| `No_AE_curves.png` | Aynı, NoAEModel için |
| `No_LSTM_curves.png` | Aynı, NoLSTMModel için |
| `No_Attention_curves.png` | Aynı, NoAttentionModel için |
| `ablation_comparison.png` | 4 modeli 3 metrikte karşılaştıran bar chart |
| `ablation_summary.csv` | Sayısal sonuçlar — README tablosuna yapıştırılır |
| `{name}_best.pt` | Her varyantın best AUC checkpoint'i |

---

### Çalıştırma

```bash
python train.py
```

`train.py` en altındaki `CSV_FILE` ve `IMG_DIR` değişkenlerini veri yollarına göre güncelle.

Tune edilmiş parametreler kullanılacaksa:
```python
run_ablation(CSV_FILE, IMG_DIR, epochs=50, lr=..., weight_decay=..., lambda_ae=..., device=DEVICE)
```

---

### Düzeltilen Bug

| Bug | Neden | Düzeltme |
|---|---|---|
| Ablation summary'de her metrik farklı epoch'lardan `max()` alınıyordu | Acc/F1/AUC'nin en iyi olduğu epoch'lar farklı olabilir → tutarsız tablo | Best AUC checkpoint yüklenerek tek seferlik `evaluate()` çağrısı |

---

### Son Adım — README Tablosunu Doldur

`results/ablation_summary.csv` oluştuktan sonra `README.md` Section 4.3'teki TBD değerlerini gerçek sonuçlarla güncelle.
