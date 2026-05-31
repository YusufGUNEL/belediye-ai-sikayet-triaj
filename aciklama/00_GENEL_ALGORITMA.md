# BelediyeAI — Proje Genel Algoritması ve Sistem Mimarisi

> **Sunum notu:** Bu belge, projeyi hiç duymamış birine bile tüm sistemi
> anlayabileceği düzeyde yazılmıştır. Teknik terimler açıklamalıdır.

---

## 1. Projenin Problemi ve Çözümü

### Problem
Bir belediyeye her gün yüzlerce, büyük belediyelerde binlerce şikayet gelir.
Bunlar telefon, web formu, mobil uygulama veya sosyal medya kanallarından
iletilir. Her şikayet:

- **Hangi birime gidecek?** (Temizlik mi? Su İdaresi mi? Zabıta mı?)
- **Ne kadar acil?** (Hemen ilgilenilsin mi? Sıraya alsın mı?)

sorularına cevap bekler. Bu kararları insan çalışanlar veriyor:
- Saatler içinde cevaplanabilen şikayetler günlerce bekleyebiliyor
- Farklı çalışanlar aynı tip şikayeti farklı birimlere yönlendirebiliyor
- Acil durumlar (su borusu patladı, elektrik çarptı) yığın içinde kaybolabiliyor

### Çözüm
**BelediyeAI**, gelen Türkçe şikayet metnini yapay zeka ile otomatik olarak okur,
sınıflandırır ve öncelik atar. Saniyeler içinde:

| Girdi | Çıktı |
|-------|-------|
| "Çankaya'da su borusu patladı, yol sular altında" | Kategori: **Su-Kanalizasyon** |
| | Departman: **ASKİ Genel Müdürlüğü** |
| | Öncelik: **Kritik (1)** — hemen ilgilenilmeli |
| | Güven: **%94.2** |

---

## 2. Sistem Mimarisi — Büyük Resim

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         BELEDİYEAI SİSTEMİ                             │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   AŞAMA 1                  AŞAMA 2                  AŞAMA 3            │
│   VERİ HAZIRLIĞI    →      MODEL EĞİTİMİ    →      CANLI KULLANIM     │
│                                                                         │
│  ┌─────────────┐         ┌─────────────┐         ┌─────────────┐      │
│  │ Veri Üret   │         │ Ön İşleme   │         │ Yeni Şikayet│      │
│  │ 15.000 adet │ ──────▶ │ Temizle +   │ ──────▶ │ Geldi       │      │
│  │ şikayet     │         │ Vektörize   │         │             │      │
│  └─────────────┘         └─────────────┘         └──────┬──────┘      │
│                                │                         │             │
│                                ▼                         ▼             │
│                         ┌─────────────┐         ┌─────────────┐      │
│                         │ 6 Model     │         │ Tahmin Et   │      │
│                         │ Eğit +      │         │ Saniyeler   │      │
│                         │ En İyiyi Seç│         │ içinde      │      │
│                         └─────────────┘         └──────┬──────┘      │
│                                │                         │             │
│                                ▼                         ▼             │
│                         ┌─────────────┐         ┌─────────────┐      │
│                         │ Değerlendir │         │ Dashboard   │      │
│                         │ Grafik + Metrik│      │ Web Arayüzü │      │
│                         └─────────────┘         └─────────────┘      │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Adım Adım Pipeline (Veri Akışı)

### ADIM 1 — Veri Üretimi (`src/data_generator.py`)
**Ne yapar:** 15.000 adet gerçekçi Türkçe şikayet metni üretir.

**Neden sahte veri?**
Gerçek belediye şikayetleri kişisel bilgi içerdiğinden kullanılamaz.
Sistem; 486 farklı şablon, 65 sokak adı, 20 Ankara ilçesi, 7 yazım stili
(resmi, sinirli, SMS dili, umutsuz...) kombinasyonuyla son derece gerçekçi
metinler üretir.

**Girdi:** Yok (config.py ayarları)
**Çıktı:** `data/raw/sikayetler.csv` (15.000 satır)

---

### ADIM 2 — Metin Ön İşleme (`src/preprocessor.py`)
**Ne yapar:** Ham şikayet metnini 11 adımda temizler, makineye anlaşılır hale getirir.

```
Ham metin: "<p>ÇANKAAA'da!!!  yol çöktü <emoji> @belediyet #sorun 3 aydır"
             │
             ▼  ADIM 0: HTML temizle
             "ÇANKAAA'da!!!  yol çöktü <emoji> @belediyet #sorun 3 aydır"
             │
             ▼  ADIM 1: Türkçe küçük harf (İ→i, I→ı DOĞRU çeviri)
             "çankaaa'da!!!  yol çöktü <emoji> @belediyet #sorun 3 aydır"
             │
             ▼  ADIM 2: URL/e-posta kaldır
             (değişmedi, URL yok)
             │
             ▼  ADIM 3: Emoji kaldır (U+024F üstü Unicode)
             "çankaaa'da!!!  yol çöktü  @belediyet #sorun 3 aydır"
             │
             ▼  ADIM 4: Sosyal medya pattern (@mention, #hashtag)
             "çankaaa'da!!!  yol çöktü    3 aydır"
             │
             ▼  ADIM 5: Noktalama tekrarı normalleştir (!!!! → !)
             "çankaaa'da!  yol çöktü    3 aydır"
             │
             ▼  ADIM 6: Sayı normalleştir (3 → sayi)
             "çankaaa'da!  yol çöktü    sayi aydır"
             │
             ▼  ADIM 7: Noktalama kaldır
             "çankaaa da  yol çöktü    sayi aydır"
             │
             ▼  ADIM 8: Uzayan karakter düzelt (çankaaa → çankaa)
             "çankaa da  yol çöktü    sayi aydır"
             │
             ▼  ADIM 9: Tekli boşluk
             "çankaa da yol çöktü sayi aydır"
             │
             ▼  ADIM 10: Stopword kaldır + kısa kelime filtrele
Temiz metin: "çankaa yol çöktü sayi aydır"
```

**Girdi:** `data/raw/sikayetler.csv`
**Çıktı:** `data/processed/sikayetler_islenmis.csv` + TF-IDF modeli

---

### ADIM 3 — Model Eğitimi (`src/trainer.py`)
**Ne yapar:** 6 farklı makine öğrenmesi algoritmasını eğitir, en iyisini seçer.

```
Eğitim Verisi (TF-IDF Matrisi)
         │
         ├──▶ Logistic Regression  → Val F1 hesapla
         ├──▶ LinearSVC            → Val F1 hesapla
         ├──▶ SGD Classifier       → Val F1 hesapla
         ├──▶ Complement NaiveBayes→ Val F1 hesapla
         ├──▶ Random Forest        → Val F1 hesapla
         └──▶ Voting Ensemble      → Val F1 hesapla
                    │
                    ▼
            En yüksek F1 → Seçildi! → models/saved/ klasörüne kaydet
```

**Ayrıca:** Öncelik (1=Kritik, 4=Düşük) için ayrı bir model eğitilir.

**Girdi:** TF-IDF matris (sayısal)
**Çıktı:** `models/saved/*.joblib` (kaydedilmiş model dosyaları)

---

### ADIM 4 — Değerlendirme (`src/evaluator.py`)
**Ne yapar:** Modelin gerçekte ne kadar başarılı olduğunu ölçer, 5 grafik üretir.

| Grafik | Dosya | Ne gösterir? |
|--------|-------|-------------|
| Confusion Matrix | `confusion_matrix.png` | Hangi kategori hangisiyle karışıyor? |
| Öncelik CM | `oncelik_cm.png` | Aciliyeti doğru tahmin ediyor mu? |
| Sınıf F1 | `sinif_f1.png` | Her kategori için ayrı başarı skoru |
| Feature Importance | `feature_importance.png` | Hangi kelimeler karara etki ediyor? |
| Öğrenme Eğrisi | `ogrenme_egrisi.png` | Daha fazla veri işe yarıyor mu? |

**Çıktı:** `evaluation/` klasörü (PNG grafikleri + `metrics.json`)

---

### ADIM 5 — Tahmin (`src/predictor.py`)
**Ne yapar:** Eğitilmiş modeli yükler, yeni şikayetleri anında sınıflandırır.

**Ek özellik:** `benzer_bul()` metodu — yeni şikayete en benzer geçmiş
şikayetleri cosine similarity ile bulur (sıfırdan arama yapmadan)

---

### ADIM 6 — Dashboard (`dashboard/app.py`)
**Ne yapar:** Tüm sistemi kullanıcı dostu web arayüzünde gösterir.

Sayfa 1 — **Tekil Tahmin:** Bir metin gir, sonucu gör
Sayfa 2 — **Toplu Analiz:** CSV yükle, hepsini analiz et
Sayfa 3 — **İstatistikler:** Genel veriye ait grafikler ve metrikler

---

## 4. Teknoloji Yığını

| Katman | Teknoloji | Neden? |
|--------|-----------|--------|
| Programlama Dili | Python 3.11+ | ML ekosistemi en geniş |
| ML Kütüphanesi | scikit-learn | Türkçe NLP için iyi destek, üretim için sağlam |
| TF-IDF Vektörizasyon | sklearn.TfidfVectorizer | Türkçe morfoloji için char n-gram eklendi |
| Veri İşleme | pandas + numpy | Standart veri analizi araçları |
| Görselleştirme | matplotlib + seaborn | Grafik üretimi |
| Web Arayüzü | Streamlit | Python ile hızlı web uygulaması |
| İnteraktif Grafik | Plotly | Dashboarddaki interaktif grafikler |
| Model Kaydetme | joblib | scikit-learn model serileştirme |
| İlerleme Çubuğu | tqdm | Veri üretiminde görsel ilerleme |

---

## 5. Proje Klasör Yapısı (Tam)

```
BelediyeAI-Sikayet-Triaj/
│
├── config.py                     ← TÜM AYARLAR BURADA (tek yer)
│   │                               DATA_SIZE=15000, kategoriler, yollar...
│
├── run_pipeline.py               ← ANA ÇALIŞTIRICI
│   │                               python run_pipeline.py        → hepsini çalıştır
│   │                               python run_pipeline.py --step data  → sadece veri
│   │                               python run_pipeline.py --step train → sadece eğit
│   │                               python run_pipeline.py --step eval  → sadece değerlendir
│
├── requirements.txt              ← GEREKLİ KÜTÜPHANEler
│
├── src/                          ← KAYNAK KODLAR
│   ├── data_generator.py         ← 15.000 şikayet üretir (486 şablon)
│   ├── preprocessor.py           ← 11 adım metin temizleme + TF-IDF
│   ├── trainer.py                ← 6 model eğitir, en iyiyi seçer
│   ├── evaluator.py              ← 5 grafik + metrics.json
│   └── predictor.py              ← Yeni şikayeti tahmin eder
│
├── dashboard/
│   └── app.py                    ← Streamlit web arayüzü
│
├── data/
│   ├── raw/
│   │   └── sikayetler.csv        ← Ham 15.000 şikayet
│   └── processed/
│       └── sikayetler_islenmis.csv ← Temizlenmiş versiyon
│
├── models/
│   └── saved/
│       ├── kategori_siniflandirici.joblib  ← Seçilen en iyi model
│       ├── oncelik_modeli.joblib           ← Öncelik tahmin modeli
│       ├── tfidf_vectorizer.joblib         ← Kelime vektörizatörü
│       ├── char_vectorizer.joblib          ← Karakter vektörizatörü
│       ├── label_encoder.joblib            ← Etiket dönüştürücü
│       └── feature_names.joblib            ← Özellik isimleri
│
├── evaluation/
│   ├── confusion_matrix.png       ← Kategori karışıklık matrisi
│   ├── oncelik_cm.png             ← Öncelik karışıklık matrisi
│   ├── sinif_f1.png               ← Sınıf bazlı F1 çubuk grafiği
│   ├── feature_importance.png     ← Önemli kelimeler
│   ├── ogrenme_egrisi.png         ← Öğrenme eğrisi
│   ├── metrics.json               ← Tüm sayısal metrikler
│   └── model_karsilastirma.json   ← 6 modelin karşılaştırması
│
└── aciklama/                      ← BU KLASÖR (dokümantasyon)
    ├── 00_GENEL_ALGORITMA.md      ← Bu dosya
    ├── 01_config_aciklama.md
    ├── 02_data_generator_aciklama.md
    ├── 03_preprocessor_aciklama.md
    ├── 04_trainer_aciklama.md
    ├── 05_evaluator_aciklama.md
    ├── 06_predictor_aciklama.md
    ├── 07_dashboard_aciklama.md
    └── 08_run_pipeline_aciklama.md
```

---

## 6. Veri Bölme Stratejisi

```
15.000 şikayet
      │
      ├── %70 → Eğitim Seti   (10.500 şikayet) — Model bu verilerden öğrenir
      ├── %10 → Doğrulama Seti  (1.500 şikayet) — Eğitim sırasında kontrol
      └── %20 → Test Seti      (3.000 şikayet) — Final değerlendirme
```

**Neden bu bölme?**
- Test seti eğitimde hiç kullanılmaz, dolayısıyla modelin "gerçek dünya" performansını ölçer
- Doğrulama seti ile en iyi model seçilir (model seçimi için test seti kullanılmaz!)
- Stratified split: Her sette 10 kategorinin dengeli temsili sağlanır

---

## 7. Teknik Terimler Sözlüğü

| Terim | Türkçe Açıklama |
|-------|-----------------|
| **TF-IDF** | "Terim Frekansı - Ters Belge Frekansı" — Bir kelimenin bir metinde ne kadar önemli olduğunu ölçer. Çok sık geçen ama anlamsız kelimeler (ve, bir, bu) otomatik olarak düşük puan alır. |
| **Sınıflandırma** | Bir şeyin hangi grupta olduğuna karar verme: "Bu şikayet Altyapı mı, Temizlik mi?" |
| **F1 Skoru** | Modelin başarısını 0-1 arasında ölçer. 1.0 = mükemmel. Hem "yanlış alarm" hem "gözden kaçırma" hatalarını birden ölçer. |
| **Accuracy** | 100 tahminin kaçı doğruydu? %95 = 100 tahminin 95'i doğru |
| **Confusion Matrix** | Modelin nerede hata yaptığını gösteren tablo. Satır=gerçek, Sütun=tahmin. Köşegen boyunca değerler büyük olmalı. |
| **Cross-validation** | Modeli birden fazla kez, farklı veri parçalarıyla eğitip test etme. Sonuç tutarlıysa model gerçekten iyi demektir. |
| **Overfitting** | Modelin eğitim verisini "ezberlemiş" olması. Eğitimde %99 başarılı ama yeni veride %60 — bu kötü. |
| **Ensemble** | Birden fazla modelin oylarını birleştirme. Demokrasi gibi — tek bir model değil, çoğunluk karar verir. |
| **Sparse Matrix** | İçinde çoğunlukla sıfır olan büyük matris. TF-IDF matrisleri böyledir: 50.000 kelime var ama bir şikayette sadece 20-30 tanesi geçer. |
| **Joblib** | Python nesnelerini (model, vektörizatör) dosyaya kaydetme ve geri yükleme kütüphanesi |
| **Cosine Similarity** | İki metnin birbirine ne kadar benzediğini 0-1 arasında ölçer. Benzer şikayet bulmak için kullanılır. |

---

## 8. Çalıştırma Komutları

```bash
# 1. Kurulum (ilk seferinde)
pip install -r requirements.txt

# 2. Tam pipeline (veri üret + eğit + değerlendir)
python run_pipeline.py

# 3. Sadece belirli adım
python run_pipeline.py --step data   # Sadece 15.000 veri üret
python run_pipeline.py --step train  # Mevcut veriyle eğit
python run_pipeline.py --step eval   # Mevcut modeli değerlendir

# 4. Dashboard (web arayüzü)
streamlit run dashboard/app.py

# 5. Tek şikayet test et (komut satırı)
python src/predictor.py
```

---

## 9. Projenin Sınırlılıkları ve Gelecek Adımlar

### Mevcut Sınırlılıklar
- Veri **sentetik** (yapay üretilmiş) — gerçek belediye verisiyle eğitildiğinde
  sonuçlar daha gerçekçi ve daha güvenilir olacak
- Türkçe morfoloji desteği kısmi — gerçek NLP (BERT tabanlı) modellerle
  daha yüksek başarı mümkün
- Benzer şikayet bulma (cosine similarity) yavaş — büyük ölçekte FAISS gibi
  vektör veritabanı gerekir

### Gelecek Adımlar
1. Gerçek belediye verisiyle fine-tuning
2. BERTurk veya mBERT entegrasyonu (derin öğrenme)
3. REST API ile mevcut belediye sistemine entegrasyon
4. Otomatik e-posta / SMS bildirimi
5. Çok dilli destek (Kürtçe, Arapça)
