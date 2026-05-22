# Bireysel Katkı Raporu

**Ad Soyad:** Zeynep Pınarsoy  
**Rol:** Veri Mühendisi & Dokümantasyon Lideri  
**Proje:** RSNA Pneumonia Detection — Çok Bloklu Derin Öğrenme Mimarisi  
**Tarih:** 22 Mayıs 2026  

---

## 1. Genel Sorumluluk Alanı

Bu projede veri hazırlama pipeline'ının tamamı ve proje dokümantasyonunun yönetimi benim sorumluluğumdaydı. Ürettiğim `dataloader.py` dosyası; ham DICOM görüntülerinden PyTorch tensörüne kadar olan tüm süreci kapsamaktadır ve diğer üç üyenin modelleri için tek veri kaynağı işlevi görmektedir.

---

## 2. Geliştirilen Bileşenler

### 2.1 `dataloader.py` — Veri Yükleme ve Ön İşleme

#### `RSNADICOMDataset` Sınıfı

RSNA veri setindeki DICOM formatındaki röntgen görüntülerini PyTorch uyumlu tensörlere dönüştüren özel `Dataset` sınıfı.

**Uygulanan adımlar:**

| Adım | Yöntem | Açıklama |
|---|---|---|
| DICOM okuma | `pydicom` | Ham piksel dizisi okunur |
| Normalizasyon | Min-max ölçekleme | Piksel değerleri 0–255 aralığına getirilir |
| Format dönüşümü | PIL `L` modu | Grayscale tensöre çevrilir |
| Boyutlandırma | `Resize(224, 224)` | Sabit girdi boyutu sağlanır |

**Hasta bazlı bölme stratejisi:**
- Bir hastaya ait birden fazla bounding box kaydı tek satıra indirilir.
- Hasta düzeyinde stratified train/val split uygulanır: **%80 eğitim / %20 validasyon**.
- `random_seed=42` ile tam tekrarlanabilirlik sağlanır.

**Veri artırma (Augmentation):**

| Küme | Dönüşümler |
|---|---|
| Eğitim | `RandomHorizontalFlip(p=0.5)` + `RandomRotation(±10°)` + `Normalize` |
| Validasyon | Resize + `Normalize` (augmentasyon yok) |

#### Yama Üretimi (LSTM için)

LSTM modülünün girdi beklentisine uygun mekansal yama dizisi üretilir:

```
image_tensor [1, 224, 224]
    → unfold + permute + view
    → sequence_tensor [49, 1024]   (7×7 ızgara, overlap'siz, 32×32 yama)
```

#### `get_rsna_loaders()` Fonksiyonu

Tüm pipeline'ı tek çağrıyla başlatan arayüz. Çıktılar:

| Tensor | Boyut | Kullanım |
|---|---|---|
| `image_tensor` | `[B, 1, 224, 224]` | AE + CNN girişi (Üye 2) |
| `sequence_tensor` | `[B, 49, 1024]` | Yardımcı dizi (Üye 3) |
| `label` | `[B]` | CrossEntropyLoss hedefi (Üye 4) |

---

### 2.2 `requirements.txt`

Projenin çalışması için gereken tüm Python bağımlılıkları yorum satırı eklenmeden listelenmiştir:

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

---

### 2.3 `README.md` — Konferans Makalesi Formatı

Proje dokümantasyonu **IEEE/CVPR konferans makalesi formatında** hazırlanmıştır. İçerdiği bölümler:

| Bölüm | İçerik |
|---|---|
| Abstract | Mimarinin ve katkının özeti |
| Introduction | Motivasyon ve 6 bloğun genel açıklaması |
| Dataset | RSNA veri seti + Nature/Scientific Reports referansı |
| Methodology | Her blok ayrı alt başlıkta, boyutlar ve tasarım kararları |
| Experiments | Hiperparametre tablosu, metrikler, sonuç tablosu |
| Ablation Studies | 4 varyantın açıklaması |
| Conclusion | Çıkarımlar ve gelecek çalışmalar |
| References | Akademik kaynaklar |

---

### 2.4 `readme.txt` — Veri Seti Referansı

Veri seti seçim gerekçesi ve erişim bilgileri:

- **Birincil kaynak:** Islam et al., 2024, *Scientific Reports* 14 — peer-reviewed makale referansı öne alındı.
- **İkincil kaynak:** Kaggle linki "veri erişimi" olarak ikincil konuma çekildi.

**Veri seti seçim gerekçesi:**  
RSNA challenge'ından gelen bu veri seti; board-certified radyologlar tarafından etiketlenmiş **26.684 frontal-view DICOM** görüntüsünden oluşmaktadır ve peer-reviewed literatürde kullanılmış olması veri kalitesini doğrulamaktadır.

---

## 3. Karşılaşılan Zorluklar ve Çözümler

### Sorun 1 — Sıfıra Bölme Hatası

**Durum:** Bazı DICOM dosyalarındaki piksel değerleri tamamen tekdüze (min = max) olduğundan min-max normalizasyonu sırasında sıfıra bölme hatası (`ZeroDivisionError`) oluşuyordu.

**Çözüm:**

```python
# Önce (hatalı)
normalized = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min())

# Sonra (düzeltilmiş)
pixel_range = pixel_array.max() - pixel_array.min()
normalized = (pixel_array - pixel_array.min()) / (pixel_range if pixel_range > 0 else 1)
```

---

### Sorun 2 — Windows'ta DataLoader Donması

**Durum:** `num_workers=4` ile çoklu işlem tabanlı veri yükleme, Windows ortamında `DataLoader`'ın sonsuza kadar donmasına yol açıyordu.

**Çözüm:** Varsayılan değer `num_workers=0` olarak ayarlandı; Windows uyumluluğu sağlandı.

---

## 4. Diğer Üyelerle Arayüz

- Üye 2, 3 ve 4'ün modelleri `image_tensor [B, 1, 224, 224]` ve `label [B]` formatında veri beklemektedir.
- `get_rsna_loaders(csv_file, img_dir)` tek çağrıyla tüm pipeline'ı başlatır; diğer üyeler veri detaylarıyla ilgilenmek zorunda kalmaz.
- Eğitim tamamlandıktan sonra `results/ablation_summary.csv` içindeki sayısal sonuçlar `README.md` sonuç tablosuna işlenecektir.

---

## 5. Sonuç

Bu projede üstlendiğim veri mühendisliği ve dokümantasyon sorumluluklarını başarıyla tamamladım. Geliştirdiğim veri pipeline'ı hem Windows hem Linux ortamlarında kararlı biçimde çalışmakta; DICOM'dan tensöre kadar olan süreci tamamen otomatik olarak yönetmektedir. IEEE/CVPR formatındaki README, projenin akademik niteliğini ön plana çıkarmaktadır.
