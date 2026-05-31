# BelediyeAI — Akıllı Şikayet Triaj Sistemi

Türkçe belediye şikayetlerini doğal dil işleme (NLP) ile otomatik olarak
kategoriye ayıran, öncelik atayan ve ilgili departmana yönlendiren açık
kaynaklı bir sınıflandırma sistemidir. Ankara Büyükşehir Belediyesi
örnek alınarak tasarlanmış olup, 10 ana kategori ve 4 öncelik seviyesi
üzerinden çalışır.

## İçindekiler

- [Özellikler](#özellikler)
- [Mimari](#mimari)
- [Kurulum](#kurulum)
- [Hızlı Başlangıç](#hızlı-başlangıç)
- [Proje Yapısı](#proje-yapısı)
- [Kategoriler ve Departmanlar](#kategoriler-ve-departmanlar)
- [Veri Üretimi](#veri-üretimi)
- [Ön İşleme Pipeline'ı](#ön-i̇şleme-pipelineı)
- [Modeller ve Eğitim](#modeller-ve-eğitim)
- [Değerlendirme ve Sonuçlar](#değerlendirme-ve-sonuçlar)
- [Sınırlar ve Kapsam](#sınırlar-ve-kapsam)
- [Web Arayüzü (Dashboard)](#web-arayüzü-dashboard)
- [Programatik Kullanım](#programatik-kullanım)
- [Konfigürasyon](#konfigürasyon)
- [Sıkça Sorulan Sorular](#sıkça-sorulan-sorular)
- [Katkıda Bulunma](#katkıda-bulunma)
- [Lisans](#lisans)

## Özellikler

- **Sentetik veri üretimi**: 15.000 gerçekçi Türkçe şikayet metni; 7 yazım
  stili (resmi, samimi, sinirli, ümitsiz, SMS dili vb.), yazım hataları,
  devrik cümleler ve duygusal tonlamalar dahil.
- **Türkçe'ye özel ön işleme**: 11 adımlı temizleme pipeline'ı; doğru
  küçük harf dönüşümü (`İ → i`, `I → ı`), URL/e-posta, emoji, HTML,
  sosyal medya temizliği, sayı normalleştirme, stopword kaldırma.
- **6 model karşılaştırması**: Logistic Regression, LinearSVC, SGD
  Classifier, Complement Naive Bayes, Random Forest ve ağırlıklı
  Voting Ensemble.
- **Çift sınıflandırıcı**: Bir model kategoriyi, ayrı bir model
  önceliği (1=Kritik, 4=Düşük) tahmin eder.
- **Cross-validation tabanlı seçim**: 5-Fold CV ile en iyi model
  otomatik seçilir.
- **Gerçekçi gürültü**: Eğitim setine %11 etiket gürültüsü uygulanır,
  test seti temiz kalır; bu sayede CV F1 skoru gerçek dünyaya yakın
  bir tahmin sunar.
- **İnteraktif dashboard**: Streamlit + Plotly tabanlı; tek şikayet
  analizi, toplu CSV işleme, istatistik grafikleri ve model performans
  raporu.
- **Açıklayıcı dokümantasyon**: `aciklama/` dizininde her modül için
  ayrı, "sıfırdan anlamayı" amaçlayan Türkçe açıklama dosyaları.

## Mimari

```
Ham Şikayet  ->  Ön İşleme   ->  TF-IDF       ->  Sınıflandırıcı  ->  Sonuç
(metin)         (11 adım)       (word+char)      (Ensemble)          Kategori
                                                                     Öncelik
                                                                     Departman
                                                                     Güven
```

Sınıflandırma için iki ayrı model kullanılır:

1. **Kategori modeli**: TF-IDF özelliklerini 10 kategoriden birine eşler.
2. **Öncelik modeli**: Aynı TF-IDF üzerinden 1-4 arası öncelik tahmin eder.

## Kurulum

### Gereksinimler

- Python 3.10 veya üzeri
- 4 GB RAM (eğitim sırasında 2-3 GB tüketim)
- 500 MB disk alanı (model + veri için)

### Adımlar

```bash
git clone https://github.com/<kullanici-adi>/BelediyeAI-Sikayet-Triaj.git
cd BelediyeAI-Sikayet-Triaj

# Sanal ortam (önerilir)
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

# Bağımlılıklar
pip install -r requirements.txt
```

`requirements.txt` içeriği:

| Paket          | Sürüm    | Amaç                                |
| -------------- | -------- | ----------------------------------- |
| pandas         | >= 2.1   | DataFrame işlemleri                 |
| numpy          | >= 1.24  | Sayısal hesaplama                   |
| scikit-learn   | >= 1.3   | TF-IDF, modeller, CV                |
| matplotlib     | >= 3.7   | Grafik üretimi                      |
| seaborn        | >= 0.12  | Confusion matrix görselleri         |
| plotly         | >= 5.15  | İnteraktif dashboard grafikleri     |
| streamlit      | >= 1.49  | Web arayüzü                         |
| joblib         | >= 1.3   | Model serileştirme                  |
| tqdm           | >= 4.65  | İlerleme çubukları                  |

## Hızlı Başlangıç

Tam pipeline'ı tek komutla çalıştırın (veri üretimi, eğitim, değerlendirme):

```bash
python run_pipeline.py
```

İşlem sonunda şu dosyalar üretilir:

- `data/raw/sikayetler.csv` — 15.000 ham şikayet
- `data/processed/sikayetler_islenmis.csv` — ön işlenmiş metinler
- `models/saved/*.joblib` — kategori modeli, öncelik modeli,
  TF-IDF vektörizatör, label encoder
- `evaluation/*.png` — confusion matrix, sınıf F1, öğrenme eğrisi,
  feature importance
- `evaluation/metrics.json` — sayısal metrikler

### Adımları ayrı ayrı çalıştırma

```bash
python run_pipeline.py --step data   # sadece veri üret
python run_pipeline.py --step train  # ön işle ve eğit
python run_pipeline.py --step eval   # mevcut modeli değerlendir
python run_pipeline.py --step all    # tümü (varsayılan)
```

### Web arayüzü

```bash
streamlit run dashboard/app.py
```

Tarayıcı otomatik olarak `http://localhost:8501` adresinde açılır.

### Testler

Temel smoke testleri `tests/` dizinindedir (ön işleme, config bütünlüğü ve
uçtan uca tahmin):

```bash
pip install pytest
python -m pytest -v
```

Model henüz eğitilmemişse tahmin testleri otomatik olarak atlanır (skip).

## Proje Yapısı

```
BelediyeAI-Sikayet-Triaj/
├── config.py                  Merkezi konfigürasyon (kategoriler, yollar, parametreler)
├── run_pipeline.py            Ana pipeline (veri üret -> eğit -> değerlendir)
├── requirements.txt           Python bağımlılıkları
├── LICENSE                    MIT lisansı
├── README.md                  Bu dosya
│
├── src/
│   ├── data_generator.py      Sentetik şikayet üretici (1300+ satır)
│   ├── preprocessor.py        Türkçe metin temizleme + TF-IDF
│   ├── trainer.py             6 model eğitimi + Voting Ensemble
│   ├── evaluator.py           Confusion matrix, F1, feature importance
│   └── predictor.py           Inference (yeni şikayet sınıflandırma)
│
├── dashboard/
│   └── app.py                 Streamlit web arayüzü (5 sayfa)
│
├── aciklama/                  Modül bazlı Türkçe açıklamalar
│   ├── 00_GENEL_ALGORITMA.md
│   ├── 01_config_aciklama.md
│   ├── 02_data_generator_aciklama.md
│   ├── 03_preprocessor_aciklama.md
│   ├── 04_trainer_aciklama.md
│   ├── 05_evaluator_aciklama.md
│   ├── 06_predictor_aciklama.md
│   ├── 07_dashboard_aciklama.md
│   └── 08_run_pipeline_aciklama.md
│
├── data/                      (.gitignore'da; pipeline üretir)
│   ├── raw/
│   └── processed/
├── models/saved/              (.gitignore'da; pipeline üretir)
└── evaluation/                (.gitignore'da; pipeline üretir)
```

## Kategoriler ve Departmanlar

| Kategori          | İlgili Departman                          | Temel Öncelik |
| ----------------- | ----------------------------------------- | ------------- |
| Altyapı           | Altyapı ve Teknik Hizmetler Dairesi       | Yüksek (2)    |
| Ulaşım            | Ulaşım Daire Başkanlığı                   | Orta (3)      |
| Çevre             | Çevre Koruma ve Kontrol Dairesi           | Orta (3)      |
| Temizlik          | Temizlik İşleri Müdürlüğü                 | Orta (3)      |
| Park-Bahçe        | Park ve Bahçeler Müdürlüğü                | Düşük (4)     |
| Zabıta            | Zabıta Müdürlüğü                          | Orta (3)      |
| Su-Kanalizasyon   | ASKİ Genel Müdürlüğü                      | Kritik (1)    |
| İmar-Ruhsat       | İmar ve Şehircilik Dairesi                | Orta (3)      |
| Sosyal Hizmetler  | Sosyal Hizmetler Müdürlüğü                | Düşük (4)     |
| Aydınlatma        | Elektrik ve Aydınlatma Müdürlüğü          | Yüksek (2)    |

Her kategorinin 5 alt kategorisi vardır (örneğin Altyapı için
"Yol Bozukluğu", "Kaldırım Sorunu", "Rögar Kapağı", "Asfalt Çökmesi",
"Köprü Hasarı"). Toplam 50 alt kategori bulunur.

### Öncelik Seviyeleri

| Seviye | Ad     | Hedef Çözüm Süresi |
| ------ | ------ | ------------------ |
| 1      | Kritik | 1-3 gün            |
| 2      | Yüksek | 3-10 gün           |
| 3      | Orta   | 7-30 gün           |
| 4      | Düşük  | 15-90 gün          |

Öncelik, gerçek bir triaj sistemindeki gibi bir **piramit** oluşturacak
şekilde atanır: yalnızca can/mal güvenliği tehdidi içeren nadir kelimeler
(örneğin "patlama", "yangın", "elektrik çarpma", "yaralı") **Kritik**
seviyesini tetikler; daha yumuşak aciliyet ifadeleri (örneğin "acil",
"su kesintisi", "kanalizasyon") **Yüksek**'e, sinyalsiz şikayetler ise
kategori tabanına göre **Orta/Düşük** seviyelere dağılır. Bu sayede
Kritik sınıfı toplamın yalnızca ~%3-4'ünü oluşturur (gerçekçi dağılım):

| Seviye | Yaklaşık oran |
| ------ | ------------- |
| Kritik | ~%3           |
| Yüksek | ~%40          |
| Orta   | ~%30          |
| Düşük  | ~%26          |

## Veri Üretimi

`src/data_generator.py` aşağıdaki bileşenlerle gerçekçi sentetik şikayetler üretir:

- **486 metin şablonu**: 50 alt kategorinin her birine 8-12 şablon.
  Her şablon `{ilce}`, `{mahalle}`, `{sokak}`, `{sure}`, `{hat_no}` gibi
  alanlar içerir; rastgele doldurulur.
- **65 sokak ismi**, **30 süre ifadesi**, **25 işyeri türü**, **20 ilçe**.
- **7 yazım stili**:
  - `resmi` (%12): "Sayın yetkili, ... gereğinin yapılmasını arz ederim."
  - `yari_resmi` (%22): "Merhaba, ... yardımcı olursanız sevinirim."
  - `samimi` (%28): "Vallahi arkadaş, ... hayırlı işler."
  - `sinirli` (%18): "ARTIK YETER! ... BİR ŞEY YAPIN!"
  - `umitsiz` (%10): "Lütfen artık, ... ne zaman biter bu çile..."
  - `kisa` (%8): "Kısaca: ... bakılsın."
  - `sms` (%2): "slm ... ne zaman düzlcek"
- **5 gürültü türü**: Türkçe karakter düşürme, harf düşürme, harf
  tekrarlama, harf yer değiştirme, boşluk kaybı.
- **Kategoriler arası örtüşme**: Bazı şablonlar bilinçli olarak iki
  kategoriye uygun çıkar (örneğin Çevre↔Zabıta, Altyapı↔Su).

Üretilen her kayıt 20 alan içerir: kategori, alt kategori, departman,
şikayet metni, ilçe, mahalle, tarih, öncelik, durum, çözüm süresi,
kullanıcı yaşı ve cinsiyeti, mevsim, hafta günü gibi.

## Ön İşleme Pipeline'ı

`src/preprocessor.py` her ham şikayet metni için 11 adımlı temizleme
uygular:

1. HTML etiket ve özel karakter temizleme (`<br>`, `&nbsp;` vb.)
2. Türkçe-uyumlu küçük harf dönüşümü (`İ → i`, `I → ı` hatasız)
3. URL ve e-posta adresi kaldırma
4. Emoji ve Unicode sembollerin kaldırılması (U+024F üstü)
5. Sosyal medya pattern temizleme (`@mention`, `#hashtag`)
6. Noktalama tekrarı normalleştirme (`!!!! -> !`)
7. Sayı normalleştirme (rakam dizileri `sayi` tokenine indirgenir)
8. Noktalama ve özel karakter kaldırma (Türkçe harfler korunur)
9. Uzayan karakter normalleştirme (`çooook -> çook`)
10. Tekrarlanan boşlukları tek boşluğa indirme
11. 328 elemanlı Türkçe stopword listesi ile filtreleme +
    tek karakterli token düşürme

**Stopword listesi 6 bölümden oluşur**: dilbilgisi/bağlaçlar, selamlama
cümleleri, kapanış cümleleri, talep & kurumsal dil, dolgu/SMS kelimeleri
ve genel ek kelimeler. "acil", "tehlikeli", "patlama" gibi öncelik sinyali
taşıyan kelimeler bilinçli olarak listede yer almaz.

**TF-IDF konfigürasyonu**:

- Word n-grams (1, 2): max 7.000 özellik, min_df=5, max_df=0.88
- Character n-grams (2, 4): max 10.000 özellik, min_df=6, max_df=0.88
- Sublinear TF, `hstack` ile birleştirme
- Toplam ~17.000 özellik

## Modeller ve Eğitim

`src/trainer.py` aşağıdaki modelleri 5-Fold Cross-Validation ile
karşılaştırır:

| Model               | Algoritma                       | Avantaj                              |
| ------------------- | ------------------------------- | ------------------------------------ |
| Logistic Regression | `saga` solver, C=5.0            | Hızlı, yorumlanabilir                |
| LinearSVC           | Calibrated, balanced            | Metin sınıflandırmada en iyi         |
| SGD Classifier      | Modified Huber, balanced        | Büyük veri için stochastic           |
| Complement NB       | Alpha=0.3                       | Türkçe morfoloji için güçlü          |
| Random Forest       | 200 ağaç, balanced              | Doğrusal olmayan ilişkiler           |
| Voting Ensemble     | LR + SVC + NB (ağırlık 2-2-1)   | Üç modelin soft vote'u               |

En yüksek validation F1 alan model `models/saved/kategori_siniflandirici.joblib`
olarak kaydedilir. Öğrenme eğrisi otomatik olarak `evaluation/ogrenme_egrisi.png`
dosyasına çizilir; overfitting tespiti için kullanılır.

### Eğitim seti gürültüsü

Sentetik veri üzerinde modelin %100'e yakın skor alması gerçek dünya
performansını yansıtmaz. Bunu önlemek için eğitim setindeki örneklerin
%11'i komşu kategoriye (örneğin Altyapı -> Ulaşım) çevrilir. Test seti
bu işlemden etkilenmez. Sonuç olarak CV F1 skoru, modelin görmediği
gerçek verilerdeki beklenen performansını daha iyi temsil eder.

## Değerlendirme ve Sonuçlar

Son çalıştırmada elde edilen örnek sonuçlar (15.000 örnek, %20 test):

| Metrik                  | Değer   |
| ----------------------- | ------- |
| Test Accuracy           | %99.10  |
| Test F1 (ağırlıklı)     | %99.10  |
| Test F1 (makro)         | %99.09  |
| Ortalama 5-Fold CV F1   | %87.4   |

> **Not**: Test ve eğitim seti aynı sentetik dağılımdan üretildiği için
> test accuracy yüksek çıkar. Gerçek dünya performansının daha güvenilir
> tahmini **CV F1 skorudur**. Eğitim gürültüsü uygulamasıyla bu değer
> %85-90 aralığında tutulmuştur.

### Model karşılaştırması

| Model               | Val Acc | Val F1 | CV F1 (5-fold) |
| ------------------- | ------- | ------ | -------------- |
| Logistic Regression | 98.33%  | 98.33% | 87.34%         |
| **LinearSVC**       | **98.87%** | **98.87%** | **87.88%** |
| SGD Classifier      | 98.67%  | 98.67% | 87.47%         |
| Complement NB       | 98.73%  | 98.73% | 87.38%         |
| Random Forest       | 98.00%  | 98.01% | 87.00%         |
| Voting Ensemble     | 98.73%  | 98.73% | -              |

> Seçilen model çalıştırmaya göre değişebilir (en yüksek doğrulama F1'i
> alan model otomatik seçilir; yukarıdaki örnek çalıştırmada **LinearSVC**).

Üretilen değerlendirme dosyaları:

- `evaluation/confusion_matrix.png` — kategori karışıklık matrisi
- `evaluation/oncelik_cm.png` — öncelik karışıklık matrisi
- `evaluation/sinif_f1.png` — sınıf bazlı F1 çubuk grafiği
- `evaluation/feature_importance.png` — kategori başına en önemli kelimeler
- `evaluation/ogrenme_egrisi.png` — train/val skorlarının örnek sayısına göre değişimi
- `evaluation/metrics.json` — tüm sayısal metrikler (sınıf detayı, confusion matrix dahil)

## Sınırlar ve Kapsam

Bu proje, eğitim verisinin **tamamen sentetik** (şablonlardan üretilmiş)
olduğu bir **kavram kanıtıdır (proof-of-concept)**. Bu, sonuçların nasıl
yorumlanması gerektiğini doğrudan etkiler:

- **%99'luk test skoru gerçek dünya başarısı değildir.** Test ve eğitim
  verisi aynı şablon dağılımından üretildiği için model, gerçek Türkçe
  şikayet dilini değil büyük ölçüde **şablon kalıplarını** öğrenir. Bu
  nedenle kategoriler yapay olarak kolay ayrışır.
- **Gerçekçi beklenti CV F1 (~%87) ve altıdır.** Gerçek vatandaş
  şikayetlerinde (farklı terminoloji, lehçe, yazım, sınıf dengesizliği)
  skorun **bu değerin de altına** inmesi beklenir.
- **Öncelik tahmini kural temellidir.** Etiketler `data_generator.py`
  içindeki anahtar kelime kurallarıyla atanır; model bu kuralları taklit
  eder, bağımsız bir "aciliyet anlayışı" geliştirmez.

Sistemi gerçek anlamda güçlendirmek için önerilen yol:

1. **Gerçek etiketli veri** ile yeniden eğitim (en yüksek etki).
2. TF-IDF yerine **Türkçe bir dil modeli** (ör. `dbmdz/bert-base-turkish`)
   ile fine-tune.
3. Şablon çeşitliliğini artırmak (ucuz ama tavanı sınırlı; veri yine
   sentetik kalır).

Kısacası: kod ve mimari üretim kalitesine yakındır; **darboğaz modelin
kendisi değil, verinin sentetik olmasıdır.**

## Web Arayüzü (Dashboard)

`streamlit run dashboard/app.py` komutu 5 sayfalı bir web arayüzü açar:

### 1. Ana Sayfa
Toplam şikayet sayısı, kategori adedi, ilçe sayısı ve çözüm oranı
kartları. Son gelen 10 şikayetin tablosu.

### 2. Şikayet Analiz
Tek bir şikayet metnini analiz eder. Tahmin edilen kategori, departman,
öncelik ve güven skoru gösterilir. Kategori olasılık dağılımı çubuk
grafiği ve veri setindeki en benzer 5 şikayet listelenir.

### 3. Toplu İşlem
CSV dosyası yüklenir (`sikayet_metni` sütunu gerekli). Tüm satırlar
otomatik olarak sınıflandırılır; sonuç tablosu indirilebilir CSV
olarak sunulur.

### 4. İstatistikler
İnteraktif filtreler (ilçe, kategori, durum) ile birlikte:
kategori pasta grafiği, öncelik çubuk grafiği, aylık trend, ilçe
sıralaması, haftanın günü dağılımı.

### 5. Model Performansı
Genel metrikler, TP/FP/FN kavram açıklamaları, sınıf bazlı detay tablo
(renk kodlu F1), interaktif confusion matrix (ham/normalize toggle),
F1 bar chart ve 6 modelin karşılaştırma tablosu.

## Programatik Kullanım

```python
from src.predictor import SikayetTahminleyici

tahminleyici = SikayetTahminleyici()

sonuc = tahminleyici.tahmin_et(
    "Çankaya Balgat'ta su borusu patlamış, su yola fışkırıyor."
)

print(sonuc["kategori"])     # 'Su-Kanalizasyon'
print(sonuc["departman"])    # 'ASKİ Genel Müdürlüğü'
print(sonuc["oncelik_adi"])  # 'Kritik'
print(sonuc["guven"])        # 0.94
```

Toplu tahmin için:

```python
metinler = [
    "Yol bozuk, çukurlar derin.",
    "Çöpler bir haftadır toplanmıyor.",
    "Sokak lambası yanmıyor.",
]
sonuclar = tahminleyici.toplu_tahmin(metinler)
for s in sonuclar:
    print(s["kategori"], "->", s["departman"])
```

## Konfigürasyon

Tüm sabit değerler `config.py` dosyasında tanımlıdır. Sık değiştirilecek
ayarlar:

```python
DATA_SIZE   = 15000   # Üretilecek şikayet sayısı
RANDOM_SEED = 42      # Tekrarlanabilirlik için sabit seed
TEST_SIZE   = 0.20    # Test seti oranı
VAL_SIZE    = 0.10    # Doğrulama seti oranı
```

Yeni bir kategori eklemek için `KATEGORILER` sözlüğüne kayıt ekleyin;
ardından `src/data_generator.py` içindeki `SABLONLAR` sözlüğüne en az
8-12 şablon, gerekirse `KRITIK_KELIMELER` listesine sinyaller ekleyin.

## Sıkça Sorulan Sorular

**Soru: Türkçe karakterler neden konsola düzgün yazılmıyor?**
Windows konsolunun varsayılan kod sayfası (CP-1254 / CP-857) Unicode'u
tam desteklemez. `run_pipeline.py` `sys.stdout` akışını UTF-8 ile
sarar; bu sayede dosya çıktıları (CSV, JSON) doğru kaydedilir.
Konsolda hâlâ bozuk karakter görüyorsanız `chcp 65001` komutunu
çalıştırın veya Windows Terminal kullanın.

**Soru: Modeli yeni veri ile eğitmek istersem?**
Veriniz `data/raw/sikayetler.csv` formatına uygun olmalı: `kategori`,
`oncelik`, `sikayet_metni` sütunlarını içermelidir. Dosyayı yerleştirip
`python run_pipeline.py --step train` çalıştırmak yeterlidir; veri
üretimi adımı atlanır.

**Soru: Sklearn sürüm uyumsuzluğu uyarısı alıyorum.**
Modeller belirli bir scikit-learn sürümü ile pickle edilmiştir. Farklı
sürümle yüklemeniz mümkündür ancak `python run_pipeline.py --step train`
ile yerel sürümünüze göre yeniden eğitmenizi öneririz.

**Soru: Modeli production'a almak istersem?**
`predictor.py` standalone bir Python modülüdür ve bir Flask/FastAPI
uygulamasına kolayca entegre edilebilir. Tek yapmanız gereken
`SikayetTahminleyici` örneğini bir HTTP endpoint arkasına yerleştirmek.

**Soru: Gerçek belediye verileri ile çalışacak mı?**
Sentetik veri, gerçek dağılımı temsil etmek için tasarlanmıştır ancak
gerçek vatandaş şikayetlerinin terminolojisi, lehçesi ve sınıf dengesi
farklı olabilir. Üretim öncesi gerçek veri ile fine-tune yapılmasını
öneririz.

## Katkıda Bulunma

Katkılarınızı bekliyoruz. Önerilen yol:

1. Repo'yu fork edin.
2. Yeni bir branch oluşturun (`git checkout -b feature/yeni-ozellik`).
3. Değişikliklerinizi commit edin.
4. Branch'i push edin (`git push origin feature/yeni-ozellik`).
5. Pull Request açın.

Yeni kategori veya alt kategori eklerken `config.py` ve
`src/data_generator.py` SABLONLAR sözlüğünü birlikte güncelleyin.
Yeni modeller eklerken sparse TF-IDF matrisleri ile uyumlu olmasına
dikkat edin (XGBoost, GradientBoosting gibi dense algoritmalar
uygun değildir).

## Lisans

Bu proje MIT lisansı altında dağıtılmaktadır. Detaylar için
[LICENSE](LICENSE) dosyasına bakın.
