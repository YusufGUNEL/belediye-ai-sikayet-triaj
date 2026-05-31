# run_pipeline.py — Ana Pipeline Orkestrasyonu

## Dosyanın Amacı

Veri üretiminden model eğitimine ve değerlendirmeye kadar **tüm adımları
sırayla çalıştıran** ana orkestrasyon dosyasıdır.

Tek bir komutla projenin tamamı çalıştırılabilir:
```bash
python run_pipeline.py
```

---

## Komut Satırı Seçenekleri

```bash
# Tüm adımları çalıştır (varsayılan)
python run_pipeline.py

# Sadece veri üret (config.py'deki DATA_SIZE=15000 kadar)
python run_pipeline.py --step data

# Mevcut veriyle sadece eğit (veri üretimini atla)
python run_pipeline.py --step train

# Mevcut modeli sadece değerlendir
python run_pipeline.py --step eval
```

**Ne zaman hangi adımı kullanmalı?**
| Senaryo | Komut |
|---------|-------|
| İlk kurulum / her şeyi sıfırla | `python run_pipeline.py` |
| Sadece veri boyutunu artırdım | `python run_pipeline.py --step data` ardından `--step train` |
| Sadece model parametrelerini değiştirdim | `python run_pipeline.py --step train` |
| Grafikleri yeniden üretmek istiyorum | `python run_pipeline.py --step eval` |

---

## Adımlar Detaylı

### ADIM 1: `adim_veri_uret()`

```python
uretici = SikayetVerisiUretici()
df = uretici.uret(DATA_SIZE)  # DATA_SIZE = 15000 (config.py'den)
df.to_csv(RAW_DATA_PATH, index=False, encoding="utf-8-sig")
```

- `SikayetVerisiUretici` → `src/data_generator.py`
- Sonuç: `data/raw/sikayetler.csv` (15.000 satır)
- UTF-8-sig encoding: Excel'in Türkçe karakterleri doğru göstermesi için BOM marker

---

### ADIM 2: `adim_onisleme(df)`

```python
# 1. Temizle
df_temiz = veri_hazirla(df)

# 2. Böl (train / val / test)
(X_train, X_val, X_test,
 y_kat_train, y_kat_val, y_kat_test,
 y_onc_train, y_onc_val, y_onc_test) = veri_bol(df_temiz)

# 3. TF-IDF vektörizasyon (SADECE train'de fit!)
onisleyici = MetinOnIsleyici()
X_train_vec, y_train_enc = onisleyici.fit_transform(X_train, y_kat_train)
X_val_vec   = onisleyici.transform(X_val)
X_test_vec  = onisleyici.transform(X_test)

# 4. Kaydet
onisleyici.kaydet()
```

Ekrana yazdırılan bilgiler:
```
Eğitim :  10800
Doğrulama:  1200
Test    :  3000
Özellik boyutu: 50000
```

---

### ADIM 3: `adim_egit(...)`

```python
egitici = ModelEgitici()
egitici.egit(X_train, y_kat_train, X_val, y_kat_val)
egitici.oncelik_egit(X_train, y_onc_train, X_val, y_onc_val)
egitici.rapor_yazdir()
egitici.ogrenme_egrisi_kaydet(X_train, y_kat_train)
egitici.kaydet()
```

Ekrana yazdırılan rapor:
```
════════════════════════════════════════════════════
Model                    Val Acc   Val F1    CV F1
────────────────────────────────────────────────────
Logistic Regression       0.9234   0.9230   0.9198
LinearSVC                 0.9412   0.9409   0.9385  ★
SGD Classifier            0.9298   0.9295   0.9271
Complement NB             0.9156   0.9148   0.9102
Random Forest             0.8934   0.8928   0.8897
Voting Ensemble           0.9378   0.9375     —
════════════════════════════════════════════════════
```

★ = En iyi model (en yüksek Val F1)

---

### ADIM 4: `adim_degerlendir(...)`

```python
degerlendirici = ModelDegerlendiricisi(model, onisleyici, sinif_isimleri)
metrikler, y_true, y_pred = degerlendirici.degerlendir(X_test, y_kat_test_enc)
degerlendirici.confusion_matrix_ciz(y_true, y_pred)
degerlendirici.sinif_f1_ciz(y_true, y_pred)
degerlendirici.feature_importance_ciz()
degerlendirici.oncelik_cm_ciz(egitici.oncelik_modeli, X_test, y_onc_test)
degerlendirici.metrikleri_kaydet(metrikler)
```

Üretilen dosyalar:
```
evaluation/
├── confusion_matrix.png  ✓
├── oncelik_cm.png        ✓
├── sinif_f1.png          ✓
├── feature_importance.png ✓
├── ogrenme_egrisi.png    ✓  (ADIM 3'te üretildi)
└── metrics.json          ✓
```

---

## Windows Türkçe Karakter Düzeltmesi

```python
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
```

Windows komut satırı varsayılan olarak `cp1252` veya `cp850` encoding kullanır.
Bu Türkçe karakterleri yanlış gösterir (ş→?, ğ→?). Bu kod stdout'u UTF-8'e
zorlar. `errors="replace"` ise çevrilemeyen karakteri `?` ile değiştirir
(program çökmez).

---

## Veri Akışı Özeti

```
config.py
    │  DATA_SIZE=15000
    │
    ▼
adim_veri_uret()
    │  → data/raw/sikayetler.csv  (15.000 satır)
    │
    ▼
adim_onisleme()
    │  → data/processed/sikayetler_islenmis.csv
    │  → models/saved/tfidf_vectorizer.joblib
    │  → models/saved/char_vectorizer.joblib
    │  → models/saved/label_encoder.joblib
    │  → models/saved/feature_names.joblib
    │  → X_train_vec, X_val_vec, X_test_vec (bellekte)
    │
    ▼
adim_egit()
    │  → models/saved/kategori_siniflandirici.joblib
    │  → models/saved/oncelik_modeli.joblib
    │  → evaluation/model_karsilastirma.json
    │  → evaluation/ogrenme_egrisi.png
    │
    ▼
adim_degerlendir()
    │  → evaluation/confusion_matrix.png
    │  → evaluation/oncelik_cm.png
    │  → evaluation/sinif_f1.png
    │  → evaluation/feature_importance.png
    │  → evaluation/metrics.json
    │
    ▼
"Pipeline tamamlandı!"
"streamlit run dashboard/app.py"
```

---

## Bağımlılık Zinciri

```
--step data
    yeterli: veri CSV'i üretir

--step train
    gerekli: data/raw/sikayetler.csv var olmalı
    üretir: model .joblib dosyaları

--step eval
    gerekli: model .joblib dosyaları var olmalı
    üretir: grafikler + metrics.json

--step all (varsayılan)
    bağımlılık yok — sıfırdan her şeyi üretir
```

---

## Beklenen Çalışma Süreleri (15.000 veri)

| Adım | Tahmini Süre |
|------|-------------|
| Veri üretimi (DATA_SIZE=15000) | ~1 saniye |
| Ön işleme + TF-IDF | ~10-20 saniye |
| 5 model + cross-validation | ~3-8 dakika |
| Öğrenme eğrisi | ~2-4 dakika |
| Değerlendirme + grafikler | ~30-60 saniye |
| **Toplam** | **~6-14 dakika** |

Süre; CPU çekirdek sayısına, veri boyutuna ve modele göre değişir.
SGD ve LinearSVC hızlı, Random Forest ve cross-validation yavaştır.
