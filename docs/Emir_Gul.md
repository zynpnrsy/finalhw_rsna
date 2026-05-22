# Bireysel Katkı Raporu

**Ad Soyad:** Emir Gül  
**Rol:** Autoencoder & CNN Lead  
**Proje:** RSNA Pneumonia Detection — Çok Bloklu Derin Öğrenme Mimarisi  
**Tarih:** 22 Mayıs 2026  

---

## 1. Genel Sorumluluk Alanı

Bu projede görüntü öznitelik çıkarımı katmanlarının tamamı benim sorumluluğumdaydı. `model.py` dosyasında geliştirdiğim 4 mimari blok ve bunları saran `FeatureExtractorModule`, diğer üyelerin doğrudan import edip kullandığı ana arayüzü oluşturmaktadır.

---

## 2. Geliştirilen Bileşenler

### 2.1 Block 1 — `ConvAutoencoder`

**Amaç:** DICOM röntgen görüntüsündeki dedektör gürültüsünü bastırmak ve görüntüyü CNN için daha temiz bir latent uzaya sıkıştırmak.

| Aşama | Katman | Girdi → Çıktı Boyutu |
|---|---|---|
| Encoder | `Conv2d × 3`, `stride=2`, `BN`, `ReLU` | `[B, 1, 224, 224]` → `[B, 128, 28, 28]` |
| Decoder | `ConvTranspose2d × 3`, `BN`, `ReLU` | `[B, 128, 28, 28]` → `[B, 1, 224, 224]` |

- Encoder çıktısı `z` → doğrudan Block 2'ye (CNNFeatureExtractor) iletilir.
- Decoder çıktısı `reconstruction` → eğitimde AE MSE kaybı için Üye 4'e iletilir.

**Önemli tasarım kararı:** Decoder son katmanında `nn.Sigmoid()` **kullanılmamıştır**. Hedef tensör (`image_tensor`) `Normalize` dönüşümü nedeniyle `[-2, 2]` aralığında olup `[0, 1]` kısıtlaması yanlış bir kayıp hesaplamasına yol açardı.

---

### 2.2 Block 2 — `CNNFeatureExtractor`

**Amaç:** AE encoder'ının ürettiği latent haritadan yüksek seviyeli görsel öznitelikler çıkarmak.

```
z [B, 128, 28, 28]
    → Conv2d(128→256, kernel=3, stride=2, padding=1)
    → BatchNorm2d → ReLU
    → [B, 256, 14, 14]
    → ResidualBlock × 2   (Block 3)
    → ChannelAttention     (Block 4)
    → [B, 256, 14, 14]
```

`CNNFeatureExtractor`, Block 3 ve Block 4'ü içinde sıralı olarak barındırır; bu sayede öznitelik çıkarım zinciri tek bir modül altında yönetilir.

---

### 2.3 Block 3 — `ResidualBlock`

**Amaç:** Derin ağlarda yaşanan gradyan kaybını atlatma bağlantıları (skip connections) ile önlemek, eğitim kararlılığını artırmak.

```
x → Conv2d → BN → ReLU → Conv2d → BN
                                    ↓
                              (+ x) → ReLU → çıktı
```

- Girdi ve çıktı boyutu değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`
- `CNNFeatureExtractor` içinde **2 adet** art arda uygulanır.

---

### 2.4 Block 4 — `ChannelAttention` (SE-Net Tarzı)

**Amaç:** Zatürreyle ilişkili patolojik yapıları barındıran kanalların ağırlığını artırmak, ilgisiz kanalları baskılamak.

```
x [B, 256, 14, 14]
    → GlobalAvgPool → [B, 256]
    → Linear(256 → 16) → ReLU
    → Linear(16 → 256) → Sigmoid
    → scale [B, 256, 1, 1]
    → x × scale → [B, 256, 14, 14]
```

- `reduction = 16` (256 / 16 = 16 boyutlu darboğaz)
- Boyut değişmez: `[B, 256, 14, 14]` → `[B, 256, 14, 14]`

---

### 2.5 `FeatureExtractorModule` — Ana Entegrasyon Arayüzü

Yukarıdaki 4 bloğu saran ve diğer üyelerin import ettiği ana modül.

```python
from model import FeatureExtractorModule

extractor = FeatureExtractorModule(latent_channels=128, cnn_out_channels=256)
global_features, lstm_sequence, reconstruction = extractor(image_tensor)
```

| Çıktı | Boyut | Alıcı |
|---|---|---|
| `global_features` | `[B, 256]` | Üye 4 — opsiyonel head girişi |
| `lstm_sequence` | `[B, 196, 256]` | Üye 3 — LSTM girişi |
| `reconstruction` | `[B, 1, 224, 224]` | Üye 4 — AE MSE loss |

**Dizi dönüşümü (`lstm_sequence` üretimi):**

```
[B, 256, 14, 14]
    → view(B, 256, 196)
    → permute(0, 2, 1)
    → [B, 196, 256]
```

14×14 = 196 mekansal konum; soldan sağa / yukarıdan aşağıya tarayan bir dizi oluşturur ve Üye 3'ün LSTM modülüne aktarılır.

---

## 3. Karşılaşılan Zorluklar ve Çözümler

### Sorun — Decoder'da Yanlış Aktivasyon Fonksiyonu

**Durum:** İlk tasarımda Decoder'ın son katmanına `nn.Sigmoid()` eklenmişti. Bu, `reconstruction` tensörünü `[0, 1]` aralığına hapsetmekteydi.

**Neden sorunlu?**  
Üye 1'in normalizasyon dönüşümü (`Normalize`) ile işlenen `image_tensor` değerleri `[-2, 2]` aralığına taşınmaktadır. `MSELoss(reconstruction, image_tensor)` hesaplanırken hedef aralığı `[-2, 2]` iken tahmin aralığı `[0, 1]` kalmakta ve AE yanlış bir hedefe doğru eğitilmekteydi.

**Çözüm:** `nn.Sigmoid()` kaldırıldı; Decoder doğrusal çıktı üretecek şekilde güncellendi.

---

## 4. Diğer Üyelerle Arayüz

- **Üye 1'den alınan:** `image_tensor [B, 1, 224, 224]`
- **Üye 3'e sağlanan:** `lstm_sequence [B, 196, 256]`
- **Üye 4'e sağlanan:** `global_features [B, 256]`, `reconstruction [B, 1, 224, 224]`

`FeatureExtractorModule`, projenin veri akışındaki merkezi köprü konumundadır; üyelerin birbirinin iç detaylarını bilmeden çalışabilmesini sağlar.

---

## 5. Boyut Doğrulama Testleri

`[B=4, 1, 224, 224]` boyutlu sentetik girişle yapılan testler:

```
FeatureExtractorModule çıktıları:
  global_features  : [4, 256]   ✅
  lstm_sequence    : [4, 196, 256]   ✅
  reconstruction   : [4, 1, 224, 224]   ✅
```

---

## 6. Sonuç

Bu projede üstlendiğim 4 mimari blok (ConvAutoencoder, CNNFeatureExtractor, ResidualBlock, ChannelAttention) ve bunları birleştiren `FeatureExtractorModule`, projenin öznitelik öğrenme altyapısını oluşturmaktadır. Decoder aktivasyon hatasının erken tespiti ve düzeltilmesi, AE kaybının doğru bir hedefe yönelik çalışmasını sağlamıştır. Tüm boyut doğrulama testleri başarıyla geçilmiştir.
