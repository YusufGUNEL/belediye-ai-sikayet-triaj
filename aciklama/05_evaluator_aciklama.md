# src/evaluator.py — Model Değerlendirme Modülü

## Dosyanın Amacı

Model eğitildikten sonra "iyi midir, kötü müdür?" sorusunu cevaplamak için
test setinde kapsamlı ölçüm yapar ve sonuçları görsel grafiklerle sunar.
**Test seti eğitimde hiç kullanılmamıştır** — bu nedenle ölçüm gerçekçidir.

Üretilen çıktılar:
```
evaluation/
├── confusion_matrix.png       ← Kategori hata analizi
├── oncelik_cm.png             ← Öncelik hata analizi
├── sinif_f1.png               ← Sınıf bazlı başarı çubuk grafiği
├── feature_importance.png     ← Kararı etkileyen kelimeler
├── ogrenme_egrisi.png         ← Daha fazla veri yardımcı olur mu?
└── metrics.json               ← Tüm sayısal metrikler
```

---

## Metrikler ve Anlamları

### Accuracy (Doğruluk)
```
Accuracy = Doğru tahmin sayısı / Toplam tahmin sayısı
```
3.000 test şikayetinin 2.823'ü doğru tahmin edildi → Accuracy = 0.941 = %94.1

**Tek başına yeterli değil!** Eğer 9 kategori nadir, 1 kategori çok yaygın olsaydı,
model hep o yaygın kategoriyi tahmin ederek yüksek accuracy elde edebilirdi.
Bu nedenle F1 skoru da hesaplanır.

### F1 Skoru

F1, iki ölçümün harmonik ortalamasıdır:
- **Precision (Kesinlik):** "Altyapı" dediğimde ne kadarı gerçekten Altyapı?
- **Recall (Duyarlılık):** Gerçek Altyapı şikayetlerinin ne kadarını yakaladık?

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

| Metrik | Açıklama | Bu projede |
|--------|---------|-----------|
| `test_accuracy` | Genel doğruluk | ~0.94 |
| `test_f1_weighted` | Sınıf büyüklüğüne göre ağırlıklı F1 | ~0.94 |
| `test_f1_macro` | Her sınıfın eşit ağırlıklı F1 | ~0.93 |

**Weighted vs Macro F1:**
- Weighted: Büyük kategorileri (çok örneği olan) daha fazla etkiler
- Macro: Her kategoriyi eşit sayar — nadir kategorilerdeki hatalar daha fazla görünür

---

## Grafik 1: Confusion Matrix (Karışıklık Matrisi)

```python
def confusion_matrix_ciz(self, y_true, y_pred):
```

**Ne gösterir?** 10×10'luk bir tablo. Satır = gerçek kategori, Sütun = tahmin edilen.

```
Örnek (basitleştirilmiş 3 kategori):
                  TAHMİN
                  Alt.  Temz.  Su
GERÇEK  Altyapı  [285    8      2 ]   ← 285 doğru, 10 yanlış
        Temizlik [  5  290      0 ]   ← 290 doğru, 5 yanlış
        Su-Kan.  [  1    0    299 ]   ← 299 doğru, 1 yanlış
```

Köşegen boyunca değerler büyük olmalı → model doğru çalışıyor.
Köşegen dışında değer varsa → o iki kategori karışıyor.

**İki panel:**
- Sol: Ham sayılar (kaç adet?)
- Sağ: Normalize edilmiş (yüzde olarak, sınıf boyutu farkını düzeltir)

---

## Grafik 2: Öncelik Karışıklık Matrisi

```python
def oncelik_cm_ciz(self, oncelik_model, X_test, y_onc_test):
```

**4×4'lük matris:** Öncelik seviyeleri 1-4 arası için.

**Özel yorum:** Öncelik seviyeleri sıralıdır (ordinal). Bu nedenle:
- 1↔2 karışması (Kritik↔Yüksek): Kabul edilebilir — yakın seviyeler
- 1↔4 karışması (Kritik↔Düşük): Ciddi hata! Acil şikayet bekletilir!

```
           TAHMİN
           Krit. Yüks. Orta  Düş.
GERÇEK Krit.[ 89    8    2    1 ]  ← 1→4 karışması çok az = iyi
       Yüks.[ 12  280   10    3 ]
       Orta [  3   15  875   12 ]
       Düş. [  1    4    8  677 ]
```

---

## Grafik 3: Sınıf Bazlı F1 Çubuk Grafiği

```python
def sinif_f1_ciz(self, y_true, y_pred):
```

Her kategori için ayrı F1 skoru hesaplanır ve yatay çubuk grafiği çizilir:

```
Su-Kanalizasyon  ████████████████████  0.971  (mavi — iyi!)
Aydınlatma       ████████████████████  0.958
Altyapı          ███████████████████   0.942
Temizlik         ██████████████████    0.931
Ulaşım           █████████████████     0.919
Park-Bahçe       ████████████████      0.899
Zabıta           ████████████████      0.891
İmar-Ruhsat      ████████████████      0.884
Sosyal Hizm.     ██████████████        0.871  (turuncu — orta)
Çevre            █████████████         0.843
                                0.85 eşiği ↑
```

**Renk kodu:**
- Mavi (≥0.85): İyi
- Turuncu (≥0.70): Orta
- Kırmızı (<0.70): Zayıf → daha fazla veri veya özellik mühendisliği gerekir

---

## Grafik 4: Feature Importance (Özellik Önemi)

```python
def feature_importance_ciz(self, top_n=20):
```

**Ne gösterir?** Logistic Regression'ın her kategori için en önemli
saydığı 20 kelime/n-gram.

Örnek:
```
Su-Kanalizasyon kategorisi için en önemli özellikler:
  boru patlak     ████████████████  0.89
  su kesinti      ████████████████  0.87
  kanalizasyon    ███████████████   0.82
  fışkırıyor      ██████████████    0.79
  sızıntı         █████████████     0.74
```

**10 alt grafik** (5 satır × 2 sütun) — her kategori için ayrı panel.

---

## Grafik 5: Öğrenme Eğrisi

(Trainer modülünde üretilir, evaluator'da değil — ama evaluation/ klasörüne kaydedilir)

```python
ogrenme_egrisi_kaydet(X_train, y_train)
```

**Ne gösterir?**
- X ekseni: Eğitimde kullanılan örnek sayısı (1.000'den 10.800'e)
- Y ekseni: F1 skoru
- Mavi çizgi: Eğitim F1
- Kırmızı çizgi: Doğrulama F1 (CV)

**İdeal senaryo:**
```
F1
1.0 ─────────── Eğitim F1 (yüksek başlayıp stabil kalır)
0.95 ─────────────────────── Doğrulama F1 (yavaşça yükselir)

      1K   3K   5K   7K   10K   Örnek Sayısı
```

Çizgiler birbirine çok yakınsa → model iyi genelleştiriyor
Eğitim çizgisi çok yüksek, doğrulama düşükse → overfitting var

---

## metrics.json

```json
{
  "test_accuracy": 0.9413,
  "test_f1_weighted": 0.9409,
  "test_f1_macro": 0.9387,
  "per_class": {
    "Altyapı": {
      "precision": 0.942,
      "recall": 0.938,
      "f1-score": 0.940,
      "support": 298
    },
    "Temizlik": { ... },
    "Su-Kanalizasyon": { ... },
    ...
  }
}
```

`support`: Test setinde o kategoriden kaç şikayet vardı?

---

## ModelDegerlendiricisi Sınıfı — Kullanım

```python
degerlendirici = ModelDegerlendiricisi(
    model=egitici.en_iyi_model,
    onisleyici=onisleyici,
    sinif_isimleri=sorted(KATEGORILER.keys()),
)

# 1. Temel metrikler
metrikler, y_true, y_pred = degerlendirici.degerlendir(X_test, y_test_enc)

# 2. Grafikleri üret
degerlendirici.confusion_matrix_ciz(y_true, y_pred)
degerlendirici.sinif_f1_ciz(y_true, y_pred)
degerlendirici.feature_importance_ciz()
degerlendirici.oncelik_cm_ciz(oncelik_modeli, X_test, y_onc_test)

# 3. JSON'a kaydet
degerlendirici.metrikleri_kaydet(metrikler)
```
