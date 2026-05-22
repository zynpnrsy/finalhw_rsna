# Bireysel Katkı Raporu

**Ad Soyad:** Jale Özcan  
**Rol:** Ablation & Training Lead  
**Proje:** RSNA Pneumonia Detection — Çok Bloklu Derin Öğrenme Mimarisi  
**Tarih:** 22 Mayıs 2026  

---

## 1. Genel Sorumluluk Alanı

Bu projede eğitim döngüsünün tasarımı, modelin 4 farklı varyantla karşılaştırmalı ablation analizinin yürütülmesi ve tüm görselleştirme çıktılarının üretilmesi benim sorumluluğumdaydı. `train.py` dosyasını geliştirdim ve mimarinin son bloğu olan `DenseHead`'i implement ettim.

---

## 2. Geliştirilen Bileşenler

### 2.1 Block 6 — `DenseHead`

**Amaç:** Üye 3'ten gelen `sequence_features [B, 512]` vektörünü binary sınıflandırma (pnömoni var / yok) logit'lerine dönüştürmek.

```
sequence_features [B, 512]
    → Dropout(0.3)
    → Linear(512, 128)
    → BatchNorm1d(128)
    → ReLU
    → Dropout(0.3)
    → Linear(128, 2)
    → logits [B, 2]
```

- `in_features` değeri `model.sequence_module.output_size` özelliğinden otomatik alınır.
- Bidirectional LSTM kullanılırsa `output_size = 1024` olur; `DenseHead` kod değişikliği gerektirmeksizin uyum sağlar.

---

### 2.2 Eğitim Döngüsü

#### `train_one_epoch()`

```
L_total = CrossEntropyLoss(logits, labels) + λ × MSELoss(reconstruction, image_tensor)
```

- `reconstruction = None` olduğunda (NoAEModel) AE kaybı otomatik olarak atlanır.
- **Optimizatör:** AdamW
- **Öğrenme hızı planlayıcısı:** CosineAnnealingLR — yumuşak azalma

#### `evaluate()`

Validasyon seti üzerinde üç metrik hesaplanır:

| Metrik | Yöntem | Özellik |
|---|---|---|
| Accuracy | `sklearn.accuracy_score` | Genel doğruluk |
| F1-Score | `sklearn.f1_score(zero_division=0)` | Dengesiz sınıf robustness'ı |
| AUC-ROC | `sklearn.roc_auc_score` | Eşik bağımsız ayırt edicilik |

---

### 2.3 Ablation Çalışmaları — 4 Varyant

**Amaç:** Her mimari bileşenin performansa katkısını izole ederek nicel olarak ölçmek.

| Model | Parametre Sayısı | Uygulanan Değişiklik |
|---|---|---|
| `FullModel` | 6.596.483 | Tam mimari — tüm 6 blok aktif |
| `NoAEModel` | 6.503.746 | AE yerine basit conv projeksiyonu; `recon = None` |
| `NoLSTMModel` | 2.884.483 | LSTM yok; `global_features [B, 256]` direkt head'e |
| `NoAttentionModel` | 6.588.291 | `ChannelAttention` → `nn.Identity()` |

#### `run_ablation()` Pipeline Akışı

```
for her varyant (FullModel, NoAEModel, NoLSTMModel, NoAttentionModel):
    1. Modeli başlat
    2. 50 epoch eğit
    3. Her epoch sonunda val metrikler hesapla
    4. En yüksek AUC'li checkpoint → results/{name}_best.pt'ye kaydet
    5. Eğitim biter bitmez best checkpoint'i yükle
    6. Tek seferlik evaluate() → tutarlı final metrikler

plot_training_curves()      → her model için eğri grafikleri → results/
plot_ablation_comparison()  → 4 modeli karşılaştıran bar chart → results/
save_summary_csv()          → results/ablation_summary.csv
```

---

### 2.4 Görselleştirme Çıktıları

Tüm grafikler `results/` klasörüne kaydedilir:

| Dosya | İçerik |
|---|---|
| `Full_curves.png` | FullModel — loss, val Acc/F1 ve AUC eğrileri |
| `No_AE_curves.png` | NoAEModel — aynı eğriler |
| `No_LSTM_curves.png` | NoLSTMModel — aynı eğriler |
| `No_Attention_curves.png` | NoAttentionModel — aynı eğriler |
| `ablation_comparison.png` | 4 modeli 3 metrikte karşılaştıran bar chart |
| `ablation_summary.csv` | Sayısal sonuçlar — README tablosuna aktarılır |
| `{name}_best.pt` | Her varyantın best AUC checkpoint'i |

---

## 3. Karşılaşılan Zorluklar ve Çözümler

### Sorun — Tutarsız Ablation Metrikleri

**Durum:** İlk implementasyonda ablation özet tablosu her metrik için bağımsız `max()` alınarak oluşturuluyordu:

```python
# Eski (hatalı) yaklaşım
results[name] = {
    "Accuracy": max(acc_history),   # epoch X'te
    "F1":       max(f1_history),    # epoch Y'de (farklı)
    "AUC":      max(auc_history),   # epoch Z'de (farklı)
}
```

**Neden sorunlu?**  
Accuracy, F1 ve AUC'nin zirve yaptığı epoch'lar genellikle farklıdır. Bu üç değerin aynı modeli temsil etmediği bir tablo oluşuyordu ve modeller arasında adil bir karşılaştırma yapılamıyordu.

**Çözüm:** Her model için eğitim boyunca en yüksek AUC'li checkpoint kaydedilir. Eğitim bittikten sonra bu checkpoint yüklenir ve **tek bir `evaluate()` çağrısıyla** Accuracy, F1 ve AUC birlikte ölçülür. Böylece üç metriğin de aynı model ağırlıklarından gelmesi garanti altına alınır.

```python
# Yeni (düzeltilmiş) yaklaşım
torch.save(model.state_dict(), f"results/{name}_best.pt")  # her epoch'ta AUC > best_auc ise
# ...
model.load_state_dict(torch.load(f"results/{name}_best.pt"))
acc, f1, auc = evaluate(model, val_loader)  # tek seferlik, tutarlı
```

---

## 4. Diğer Üyelerle Arayüz

- **Üye 3'ten alınan:** `HybridModel` (FeatureExtractor + SequenceModule), `sequence_module.output_size`
- **Üye 1'den alınan:** `get_rsna_loaders()` — train ve val DataLoader
- **Üye 3'e bildirilen:** Ablation varyantlarının `NoLSTMModel` için `global_features [B, 256]` kullandığı; bu durumda `DenseHead` giriş boyutunun `256` olduğu
- Eğitim sonrası `results/ablation_summary.csv` → Üye 1 bu dosyayı `README.md` sonuç tablosuna işler

---

## 5. Çalıştırma

```bash
python train.py
```

`train.py` dosyasının en altındaki `CSV_FILE` ve `IMG_DIR` değişkenlerini veri yollarına göre güncelleyin.

Tune edilmiş hiperparametrelerle çalıştırmak için:

```python
run_ablation(
    CSV_FILE, IMG_DIR,
    epochs=50,
    lr=0.000312,
    weight_decay=0.000041,
    lambda_ae=0.12,
    device=DEVICE
)
```

---

## 6. Ablation Sonuçları

> `results/ablation_summary.csv` oluştuktan sonra aşağıdaki tablo gerçek değerlerle doldurulacaktır.

| Model | Accuracy | F1-Score | AUC-ROC |
|---|---|---|---|
| FullModel | TBD | TBD | TBD |
| NoAEModel | TBD | TBD | TBD |
| NoLSTMModel | TBD | TBD | TBD |
| NoAttentionModel | TBD | TBD | TBD |

---

## 7. Boyut Doğrulama Testleri

`[B=2, 1, 224, 224]` boyutlu sentetik girişle ablation forward + backward geçişleri:

```
FullModel        → logits=[2,2]  loss=1.1296  recon=[2,1,224,224]  ✅
NoAEModel        → logits=[2,2]  loss=0.8841  recon=None           ✅
NoLSTMModel      → logits=[2,2]  loss=0.9716  recon=[2,1,224,224]  ✅
NoAttentionModel → logits=[2,2]  loss=1.1328  recon=[2,1,224,224]  ✅
```

---

## 8. Sonuç

Bu projede üstlendiğim eğitim altyapısı ve ablation pipeline'ı, mimarinin her bileşeninin katkısını nicel olarak ölçmeye olanak tanımaktadır. Ablation metrik tutarsızlığı hatasının tespiti ve best-checkpoint tabanlı değerlendirmeye geçiş, sonuç tablosunun güvenilirliğini doğrudan artırmıştır. `DenseHead`'in `output_size` özelliğine bağlı otomatik boyutlandırması ise bidirectional LSTM gibi konfigürasyon değişikliklerinde gereksiz kod düzenlemelerini ortadan kaldırmaktadır.
