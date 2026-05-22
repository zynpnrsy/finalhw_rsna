# Zeynep Pınarsoy — Üye 1
## Veri Mühendisi & Dokümantasyon Lideri

---

## Katkılar

### `dataloader.py`

RSNA Pneumonia Detection veri setini PyTorch pipeline'ına hazırlayan `RSNADICOMDataset` sınıfı ve `get_rsna_loaders()` fonksiyonu.

**Veri okuma:**
- DICOM (`.dcm`) formatındaki röntgen görüntüleri `pydicom` ile okunur
- Piksel dizisi 0–255 arasına min-max ölçekleme ile normalize edilir
- PIL üzerinden grayscale `L` moduna dönüştürülür

**Split stratejisi:**
- Hasta bazında gruplama — bir hastanın birden fazla bounding box'ı tek satıra indirilir
- Stratified train/val split (%80 / %20), sınıf dağılımı korunur
- `random_seed=42` ile tekrarlanabilirlik sağlanır

**Augmentation:**
- Eğitim: `RandomHorizontalFlip(p=0.5)` + `RandomRotation(±10°)` + `Normalize`
- Validasyon: saf resize + normalize

**Patch üretimi (LSTM için):**
- `image_tensor [1, 224, 224]` → 7×7 grid → `sequence_tensor [49, 1024]`
- `unfold` + `permute` + `view` ile overlap'siz yamalar

**`get_rsna_loaders()` çıktıları:**

| Tensor | Boyut | Kullanım |
|---|---|---|
| `image_tensor` | `[B, 1, 224, 224]` | AE + CNN girişi |
| `sequence_tensor` | `[B, 49, 1024]` | (Üye 3 CNN özniteliklerini kullanır) |
| `label` | `[B]` | CrossEntropyLoss hedefi |

**Düzeltilen buglar:**
- Tekdüze piksel değerli DICOM'da `max - min = 0` → division by zero → `pixel_range if pixel_range > 0 else 1` guard
- Windows'ta `num_workers=4` → DataLoader freeze → default `num_workers=0`

---

### `requirements.txt`

Tüm bağımlılıklar yorum satırsız, temiz liste:

```
torch, torchvision, pandas, numpy, scikit-learn,
pydicom, Pillow, optuna, matplotlib, seaborn
```

---

### `README.md`

IEEE/CVPR konferans makalesi formatında proje dokümantasyonu:

- **Abstract** — mimari ve katkının özeti
- **Introduction** — motivasyon ve 6 blok listesi
- **Dataset** — RSNA + Nature/Scientific Reports referansı, gerekçelendirme
- **Methodology** — her blok ayrı alt başlıkta, boyutlar ve tasarım kararları
- **Experiments** — hyperparameter tablosu, metrikler, sonuç tablosu (eğitim sonrası doldurulacak)
- **Ablation Studies** — 4 varyant açıklaması
- **Conclusion** + **References**

---

### `readme.txt`

Veri seti referansı Nature/Scientific Reports makalesi öne alınarak güncellendi; Kaggle linki "data access" olarak ikincil konuma çekildi.

**Veri seti seçim gerekçesi:**

Dataset, RSNA tarafından düzenlenmiş klinik bir challenge'dan gelmekte olup peer-reviewed literatürde (Islam et al., 2024, *Scientific Reports* 14) kullanılmıştır. 26.684 frontal-view DICOM röntgen görüntüsü, board-certified radyologlar tarafından etiketlenmiştir.

---

## Sorumluluk Sınırı

- Kişi 2, 3, 4'ün modelleri için `image_tensor [B, 1, 224, 224]` ve `label [B]` formatında veri sağlar
- `get_rsna_loaders(csv_file, img_dir)` tek fonksiyon çağrısıyla tüm pipeline'ı başlatır
- Eğitim tamamlandıktan sonra `results/ablation_summary.csv` değerlerini `README.md` sonuç tablosuna işler
