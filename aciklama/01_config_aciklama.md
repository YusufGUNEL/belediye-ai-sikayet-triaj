# config.py — Merkezi Konfigürasyon Dosyası

## Dosyanın Amacı

`config.py` projedeki **tek ayar noktasıdır.** Tüm yollar, parametreler ve
sabit değerler burada tanımlanır. Diğer hiçbir Python dosyasında sabit sayı
veya yol (`"C:\...\..."`) yazılmamıştır.

**Neden bu önemli?**
Örneğin veri boyutunu değiştirmek istediğinizde sadece `config.py`'deki
`DATA_SIZE = 15000` satırını düzeltmek yeterlidir. 6 farklı dosyaya gitmenize
gerek yoktur.

---

## Dosya Yolları

```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
```
Projenin kök dizinini otomatik bulur. `__file__` değişkeni her zaman
`config.py`'nin gerçek konumunu verir; bu sayede proje başka bir bilgisayara
taşındığında bile yollar bozulmaz.

### Veri Yolları
| Değişken | Yol | Açıklama |
|----------|-----|----------|
| `RAW_DATA_PATH` | `data/raw/sikayetler.csv` | data_generator'ın yazdığı ham CSV |
| `PROCESSED_DATA` | `data/processed/sikayetler_islenmis.csv` | Temizlenmiş, modele hazır CSV |

### Model Yolları
| Değişken | Dosya | İçerik |
|----------|-------|--------|
| `CLASSIFIER_PATH` | `kategori_siniflandirici.joblib` | Seçilen en iyi kategori modeli |
| `VECTORIZER_PATH` | `tfidf_vectorizer.joblib` | Kelime TF-IDF vektörizatörü |
| `LABEL_ENCODER_PATH` | `label_encoder.joblib` | Kategori ismi ↔ sayı dönüştürücü |
| `PRIORITY_MODEL_PATH` | `oncelik_modeli.joblib` | Öncelik (1-4) tahmin modeli |
| `FEATURE_NAMES_PATH` | `feature_names.joblib` | TF-IDF özellik isimleri listesi |

### Değerlendirme Yolları
| Değişken | Dosya | Ne üretir? |
|----------|-------|-----------|
| `CONFUSION_MATRIX_PATH` | `confusion_matrix.png` | Kategori karışıklık matrisi |
| `METRICS_PATH` | `metrics.json` | Tüm sayısal metrikler |
| `FEATURE_IMP_PATH` | `feature_importance.png` | Önemli kelimeler grafiği |
| `SINIF_F1_PATH` | `sinif_f1.png` | Sınıf bazlı F1 çubuk grafiği |
| `ONCELIK_CM_PATH` | `oncelik_cm.png` | Öncelik karışıklık matrisi |
| `OGRENME_EGRISI_PATH` | `ogrenme_egrisi.png` | Öğrenme eğrisi grafiği |

---

## Veri Üretim Parametreleri

```python
DATA_SIZE   = 15000   # Üretilecek toplam şikayet sayısı
RANDOM_SEED = 42      # Rastgelelik sabiti (42: bilim ve mühendislikte standart)
TEST_SIZE   = 0.20    # Verinin %20'si test için ayrılır
VAL_SIZE    = 0.10    # Verinin %10'u doğrulama için ayrılır
```

**RANDOM_SEED nedir?** Bilgisayar "rastgele" sayı üretirken aslında bir
formül kullanır. Aynı seed değeriyle her çalıştırmada aynı "rastgele" sonuç
çıkar. Bu sayede deney tekrarlanabilir: aynı kodu iki kişi çalıştırırsa
aynı sonucu alır.

**Veri bölme hesabı:**
- 15.000 şikayetin %20'si = 3.000 → test seti
- Kalan 12.000'in %10'u = 1.200 → doğrulama seti
- Kalan 10.800 → eğitim seti

---

## Kategoriler (KATEGORILER)

10 ana kategori, her birinin departmanı ve 5 alt kategorisi tanımlıdır:

| Kategori | Departman | Temel Öncelik |
|----------|-----------|---------------|
| Altyapı | Altyapı ve Teknik Hizmetler Dairesi | 2 (Yüksek) |
| Ulaşım | Ulaşım Daire Başkanlığı | 3 (Orta) |
| Çevre | Çevre Koruma ve Kontrol Dairesi | 3 (Orta) |
| Temizlik | Temizlik İşleri Müdürlüğü | 3 (Orta) |
| Park-Bahçe | Park ve Bahçeler Müdürlüğü | 4 (Düşük) |
| Zabıta | Zabıta Müdürlüğü | 3 (Orta) |
| Su-Kanalizasyon | ASKİ Genel Müdürlüğü | **1 (Kritik)** |
| İmar-Ruhsat | İmar ve Şehircilik Dairesi | 3 (Orta) |
| Sosyal Hizmetler | Sosyal Hizmetler Müdürlüğü | 4 (Düşük) |
| Aydınlatma | Elektrik ve Aydınlatma Müdürlüğü | 2 (Yüksek) |

**`base_oncelik`:** Her kategorinin varsayılan önceliği. Su-Kanalizasyon
kategorisi 1 (Kritik) olarak ayarlanmıştır çünkü su ve kanalizasyon arızaları
genellikle acil müdahale gerektirir.

---

## Öncelik Seviyeleri

```python
ONCELIK_SEVIYELERI = {
    1: {"ad": "Kritik",  "renk": "#d32f2f"},  # Kırmızı — hemen müdahale!
    2: {"ad": "Yüksek",  "renk": "#f57c00"},  # Turuncu — bugün
    3: {"ad": "Orta",    "renk": "#fbc02d"},  # Sarı — bu hafta
    4: {"ad": "Düşük",   "renk": "#388e3c"},  # Yeşil — sıraya al
}
```

---

## Anahtar Kelimeler (Öncelik Artırıcı)

```python
KRITIK_KELIMELER = ["patlama", "yangın", "tehlike", "acil", "çöküş",
                    "elektrik çarpma", "yaralı", "kaza", ...]

YUKSEK_KELIMELER = ["su kesinti", "boru", "kanalizasyon", "sarkmış",
                    "devrilme", "uzun süredir", ...]
```

Bu kelimeler `predictor.py`'de öncelik tahminini artırmak için kullanılır.
Bir şikayet "patlama" içeriyorsa, model Orta öncelik tahmin etse bile
sistem Kritik'e yükseltebilir.

---

## Ankara İlçeleri (ILCELER)

20 Ankara ilçesi nüfus ağırlıklarıyla tanımlıdır:

```python
ILCELER = {
    "Çankaya":    0.18,   # En yüksek ağırlık (en kalabalık)
    "Keçiören":   0.17,
    "Mamak":      0.13,
    ...
    "Akyurt":     0.005,  # En düşük ağırlık (küçük ilçe)
}
```

Veri üretiminde ilçe seçimi bu ağırlıklara göre yapılır. Çankaya'dan
Nallıhan'a göre çok daha fazla şikayet gelir — gerçek hayatı yansıtır.

---

## Şikayet Durumları

```python
DURUMLAR          = ["Beklemede", "İnceleniyor", "İşlemde", "Çözüldü", "Reddedildi"]
DURUM_AGIRLIKLARI = [0.20, 0.15, 0.25, 0.30, 0.10]
```

Şikayetlerin %30'u "Çözüldü", %10'u "Reddedildi" olarak oluşturulur.
Bu oran gerçek belediye istatistiklerine yakın tutulmuştur.

---

## Çözüm Süresi

```python
COZUM_SURESI = {
    1: (1, 3),    # Kritik: 1-3 gün
    2: (3, 10),   # Yüksek: 3-10 gün
    3: (7, 30),   # Orta:   7-30 gün
    4: (15, 90),  # Düşük:  15-90 gün
}
```

Her şikayet kaydına bu aralıktan rastgele bir çözüm süresi atanır.
Kritik şikayetler 1-3 gün içinde çözülmesi beklenir.
