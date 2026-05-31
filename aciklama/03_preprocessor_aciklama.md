# src/preprocessor.py — Metin Ön İşleme Modülü

## Dosyanın Amacı

Makine öğrenmesi modelleri ham metni okuyamaz — matematiksel sayılara
ihtiyaç duyar. Bu dosya iki işi yapar:

1. **Temizleme:** Ham şikayet metnini 11 adımda temizler
2. **Dönüştürme:** Temiz metni TF-IDF ile sayısal matrise çevirir

---

## 11 Adımlı Temizleme Pipeline'ı

### ADIM 0 — HTML Etiket Temizleme (`html_temizle`)

**Neden?** Şikayetler bazen web formundan gelir. Tarayıcı HTML kodunu
metin olarak gönderebilir:
```
Girdi:  "<p>Merhaba &amp; iyi günler</p><br/>Yol bozuk."
Çıktı:  "Merhaba  iyi günler   Yol bozuk."
```

Ne kaldırılır?
- `<br>`, `<p>`, `<div>` gibi HTML etiketleri
- `&nbsp;`, `&amp;`, `&lt;` gibi HTML özel karakterler
- `&#160;`, `&#8217;` gibi numerik HTML karakter kodları

---

### ADIM 1 — Türkçe Küçük Harf (`tr_lowercase`)

**Neden özel bir fonksiyon?**
Python'un standart `.lower()` fonksiyonu Türkçe için yanlış çalışır:

```python
"İSTANBUL".lower()  → "istanbul"   ✓ doğru
"ISTANBUL".lower()  → "istanbul"   ✗ YANLIŞ! (I → i olmalı, ama ı'ya çevrilmeli)
```

Bu dosyadaki özel çözüm:
```python
TR_LOWER_MAP = str.maketrans(
    "ABCDEFGHIİJKLMNOÖPRSŞTUÜVYZÇĞ",
    "abcdefghıijklmnoöprsştuüvyzçğ"
)
```
Bir dönüşüm tablosu kullanılır. `I → ı`, `İ → i` doğru çevrilir.

```
Girdi:  "ÇANKAYA'DA YOL BOZUK"
Çıktı:  "çankaya'da yol bozuk"   ← I→ı doğru!
```

---

### ADIM 2 — URL ve E-posta Kaldırma

```
Girdi:  "Detaylar için http://example.com adresine bak, mail@test.com"
Çıktı:  "Detaylar için   adresine bak,  "
```

Regex: `http\S+|www\.\S+|\S+@\S+`

---

### ADIM 3 — Emoji Kaldırma (`emoji_kaldir`)

**Neden?** Emojiler TF-IDF'te anlamsız tokenlar üretir.

**Teknik yaklaşım:** Türkçe karakterler Unicode'da `U+0000` ile `U+024F`
arasındadır (Basic Latin + Latin Extended). Bu aralığın dışındaki her
karakter emoji veya sembol kabul edilip kaldırılır.

```
Girdi:  "Yol bozuk <emoji><emoji> acil çözüm lazım <emoji>"
Çıktı:  "Yol bozuk                    acil çözüm lazım       "
```

---

### ADIM 4 — Sosyal Medya Temizleme (`sosyal_medya_temizle`)

```
Girdi:  "@belediye_ankara #yolsorunu şikayet ediyorum"
Çıktı:  "  şikayet ediyorum"
```

Ne kaldırılır?
- `@kullanıcıadı` — mention'lar
- `#hashtag` — etiketler

---

### ADIM 5 — Noktalama Normalleştirme (`noktalama_normalize`)

Sosyal medyada insanlar duygu yoğunluğunu tekrarlayan noktalama ile gösterir:

```
Girdi:  "Artık yeter!!!! Ne zaman gelecek????"
Çıktı:  "Artık yeter! Ne zaman gelecek?"
```

| Dönüşüm | Açıklama |
|---------|---------|
| `!!!!` → `!` | Birden fazla ünlem → tek ünlem |
| `????` → `?` | Birden fazla soru işareti → tek |
| `......` → `...` | Üç nokta (ellipsis) korunur |
| `---` → `-` | Çizgi tekrarı |

**Önemli:** Bu adım noktalama KALDIRMADAN önce çalışır (ADIM 7'den önce).
Çünkü ADIM 7'de zaten noktalama kaldırılır; bu adım önce normalleştirir.

---

### ADIM 6 — Sayı Normalleştirme (`sayi_normalize`)

```
Girdi:  "3 aydır boru patlak, 5 noktada sorun var"
Çıktı:  "sayi aydır boru patlak, sayi noktada sorun var"
```

**Neden?** "3" ve "5" sayıları TF-IDF'te farklı özellikler olur.
Her ikisi de "sayi" tokeni olursa model "kaç" değil "sayı var" sinyalini öğrenir.

**Kritik sıra:** Bu adım ADIM 7'den (noktalama kaldırma) ÖNCE olmalıdır.
Eğer ADIM 7 önce çalışsaydı, "3" ve "5" zaten silinirdi, "sayi" tokeni
hiç oluşmazdı.

---

### ADIM 7 — Noktalama ve Özel Karakter Kaldırma

```python
re.sub(r"[^a-züğışöç\s]", " ", metin)
```

Bu regex şunu der: "Türkçe küçük harf (a-z + üğışöç) ve boşluk
dışında her şeyi boşlukla değiştir."

```
Girdi:  "çankaya'da! yol çöktü. sayi aydır"
Çıktı:  "çankaya da  yol çöktü  sayi aydır"
```

Korunan karakterler: `a-z`, `ü`, `ğ`, `ı`, `ş`, `ö`, `ç`, boşluk

---

### ADIM 8 — Uzayan Karakter Normalleştirme (`tekrar_normalize`)

```
Girdi:  "çooooook kötü, gerçekkkkten berbat"
Çıktı:  "çook kötü, gerçekken berbat"
```

Regex: `(.)\1{2,}` → aynı karakterin 3+ tekrarını 2'ye indirir.

---

### ADIM 9 — Tekli Boşluk

Önceki adımlar birçok karakter sildiği için metin içinde birden fazla
boşluk oluşur. Bu adım hepsini tek boşluğa indirir:

```
Girdi:  "çankaya    da   yol   bozuk"
Çıktı:  "çankaya da yol bozuk"
```

---

### ADIM 10 — Stopword Kaldırma + Kısa Token Filtresi

**Stopword nedir?** "ve", "bir", "bu", "da" gibi anlam taşımayan ama
çok sık geçen kelimeler. Bunları çıkarmak hem boyutu küçültür hem de
modelin gerçek anlam kelimelerine odaklanmasını sağlar.

**Bu projedeki stopword listesi 5 bölümden oluşur:**
1. Dilbilgisi / bağlaçlar / zamirler (ve, bir, bu, da...)
2. Selamlama cümleleri (sayın, merhaba, iyi günler...)
3. Kapanış cümleleri (saygılarımla, teşekkürler, arz ederim...)
4. Talep & kurumsal dil (talep ediyorum, gereğinin yapılmasını...)
5. Dolgu / SMS kelimeleri (yani, falan, mrb, plz...)

**Önemli NOT:** "acil", "tehlikeli", "patlama" gibi öncelik sinyali
taşıyan kelimeler stopword listesine EKLENMEMİŞTİR — kasıtlı olarak.

**Kısa token filtresi:** 1 karakterlik tokenlar (a, e, ı...) da kaldırılır.

---

## TF-IDF Vektörizasyon

Temizlenmiş metin hâlâ string (yazı). TF-IDF bunu sayısal matrise çevirir.

### TF-IDF Nedir?

**TF (Term Frequency):** Bir kelime bu metinde kaç kez geçiyor?
**IDF (Inverse Document Frequency):** Bu kelime tüm metinlerde ne kadar nadir?

Formül: `TF-IDF(kelime) = TF × IDF`

Örnek:
- "bozuk" kelimesi bir şikayette 3 kez geçiyor (yüksek TF) ve nadir (yüksek IDF) → yüksek skor
- "bir" kelimesi her şikayette geçiyor (düşük IDF) → düşük skor, anlamsız

### İki Vektörizatör

```python
# 1. Kelime n-gramları (1,2)
# "yol bozuk" → ["yol", "bozuk", "yol bozuk"]
TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),    # tekli ve ikili kelime grupları
    min_df=2,              # en az 2 belgede geçmeli (nadir kelimeleri kaldır)
    max_df=0.95,           # tüm belgelerin %95'inden fazlasında geçen kaldır
    sublinear_tf=True,     # log(1 + tf) — aşırı tekrarı dengele
    max_features=30_000,   # en fazla 30.000 özellik
)

# 2. Karakter n-gramları (2,4) — Türkçe için kritik!
# "bozuk" → ["bo", "oz", "zu", "uk", "boz", "ozu", "zuk", "bozu", "ozuk"]
TfidfVectorizer(
    analyzer="char_wb",    # kelime içi karakter n-gramları
    ngram_range=(2, 4),
    max_features=20_000,
)
```

**Neden karakter n-gramları?** Türkçe eklemeli bir dildir. "bozuk", "bozulmuş",
"bozuldu" hepsi aynı kökten gelir. Karakter n-gramları bu ekleri otomatik
yakalar; model kök benzerliğini öğrenir.

### Birleşik Matris

```
Kelime TF-IDF (30.000 özellik)
                +
Karakter TF-IDF (20.000 özellik)
                =
Birleşik Matris (50.000 özellik)
```

Her şikayet 50.000 boyutlu bir vektör haline gelir. Çoğu değer sıfırdır
(sparse matrix = seyrek matris).

---

## MetinOnIsleyici Sınıfı

Fit/Transform interface'i sağlar (scikit-learn standardı):

```python
onisleyici = MetinOnIsleyici()

# Eğitim sırasında: vektörizatörü eğit + dönüştür
X_train_vec, y_enc = onisleyici.fit_transform(X_train, y_train)

# Test sırasında: sadece dönüştür (eğitilmiş vektörizatörle)
X_test_vec = onisleyici.transform(X_test)

# Kaydet (bir kez eğitilir, hep kullanılır)
onisleyici.kaydet()   # → models/saved/*.joblib

# Yükle (tahmin zamanında)
onisleyici = MetinOnIsleyici.yukle()
```

**Neden fit ve transform ayrı?**
Vektörizatör eğitim verisinden öğrenir (hangi kelimeler var, IDF değerleri).
Test verisini eğitim verisinin kelime dağarcığıyla dönüştürür.
Test verisinden hiçbir şey öğrenmez — bu çok önemli, yoksa veri sızıntısı
(data leakage) olur.

---

## Özet: Bir Şikayet Nasıl Sayıya Dönüşür?

```
Ham metin (string)
        │
        ▼  11 adım temizleme
Temiz metin (string)
        │
        ▼  Kelime TF-IDF → 30.000 boyutlu vektör
        │  Karakter TF-IDF → 20.000 boyutlu vektör
        │  scipy.hstack → birleştir
        ▼
[0, 0, 0.23, 0, 0, 0.41, 0, 0.17, 0, ...]  ← 50.000 sayı
        │
        ▼  Model
Kategori tahmini: "Altyapı"
```
