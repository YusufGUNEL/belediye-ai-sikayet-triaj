# src/data_generator.py — Sentetik Şikayet Veri Üreticisi

## Dosyanın Amacı

Gerçek belediye şikayetleri kişisel bilgi içerdiğinden direkt kullanılamaz.
Bu dosya, gerçek vatandaş yazım alışkanlıklarını taklit eden 15.000 adet
**sentetik (yapay üretilmiş)** şikayet metni üretir.

**Temel Prensip:**
```
Şablon seç → Yer doldur → Stil uygula → Gürültü ekle → Gerçekçi metin
```

---

## Veri Üretim Mimarisi

### 1. Şablonlar (486 Adet)

Her kategori ve alt kategori için onlarca farklı şablon tanımlıdır.
Şablonlar süslü parantez `{...}` ile doldurulacak yerleri gösterir:

```python
# Örnek şablon (Altyapı/Yol Bozukluğu):
"{ilce} {sokak} Caddesi'nde yol {sure} bozuk, {arac} geçemiyor."

# Doldurulunca:
"Çankaya Atatürk Caddesi'nde yol 3 aydır bozuk, arabalar geçemiyor."
```

**Şablon çeşitleri:**
| Tip | Örnek |
|-----|-------|
| Standart | "Yol bozuk, {sure} düzeltilmiyor." |
| Soru | "Ne zaman gelecek, {sure} bekliyoruz?" |
| Numaralı liste | "Sorunlar: 1) {sorun1} 2) {sorun2}" |
| Aile etkisi | "Yaşlı annem/çocuklarım bu durumdan etkileniyor" |
| Mevsim aciliyeti | "Kış geliyor, {sure} çözülmedi" |
| Karşılaştırma | "Komşu mahallede çözüldü ama bizde hâlâ..." |
| Mali etki | "İşyerim {sure} bundan zarar görüyor" |

### 2. Doldurma Değerleri

```python
SOKAK_ISIMLERI = [65 adet]   # Atatürk, Lale, Karadeniz, Şehit, Bahar...
SURE_IFADELERI = [30 adet]   # "3 gündür", "aylardır", "kış başından beri"...
ILCELER        = [20 adet]   # Çankaya, Keçiören, Mamak...
```

Özellikle `SURE_IFADELERI` çeşitliliği önemlidir:
- Resmi: "3 gündür", "1 aydır"
- Halk dili: "baya zaman oldu", "bi kaç aydır"
- Duygusal: "defalarca şikayet etmemize rağmen hâlâ", "bitmek bilmiyor"
- Mevsimsel: "kış başından beri", "bayramdan beri"
- SMS: "3 hftdr", "aylardır ya"

### 3. Yazım Stilleri (7 Adet)

Her şikayet rastgele bir yazım stiliyle başlar ve biter:

| Stil | Giriş Örneği | Kapanış Örneği |
|------|--------------|----------------|
| Resmi | "Sayın yetkili," | "Gereğinin yapılmasını saygılarımla arz ederim." |
| Yarı resmi | "İyi günler," | "Yardımcı olursanız sevinirim, teşekkürler." |
| Samimi | "Merhaba ya," | "Çözerseniz iyi olur ya." |
| Sinirli | "ARTIK YETER!" | "Bu kabul edilemez, çözüm istiyorum derhal!" |
| Umutsuz | "Allah rızası için," | "Yorulduk gerçekten..." |
| Kısa | "Kısaca:" | "Bakılsın." |
| SMS | "Slm mrb" | "lütfn baksanız" |

### 4. Gerçekçilik Gürültüsü

Üretilen metne kasıtlı "hatalar" eklenir — çünkü gerçek vatandaşlar
mükemmel yazmaz:

```python
def gurultu_ekle(metin):
    # %15 ihtimalle: BÜYÜK HARF (vurgu amaçlı)
    # %10 ihtimalle: "çooook", "iyyy" (uzayan karakter)
    # %20 ihtimalle: yazım yanlışları
    # %15 ihtimalle: ekstra noktalama !!!
```

### 5. Ambiguous (Belirsiz) Şablonlar

Gerçek verinin mükemmel olmadığını simüle etmek için her alt kategoriye
2 adet bilinçli olarak "belirsiz" şablon eklenmiştir. Bu şablonlar iki
farklı kategoriye atanabilecek metinler içerir:

```
Çevre ↔ Zabıta:       "Komşumun işyeri hem gürültü hem duman çıkarıyor"
Altyapı ↔ Ulaşım:     "Yoldaki çukur nedeniyle otobüs geçemiyor"
Su ↔ Altyapı:         "Yolun ortasından su fışkırıyor"
```

**Neden?** Modelin 1.00 gibi gerçekçi olmayan mükemmel skor almaması için.
Gerçek dünyada da aynı cümle birden fazla kategoriye girebilir.

---

## Üretilen CSV Dosyası Sütunları

```
data/raw/sikayetler.csv (15.000 satır)
```

| Sütun | Tip | Örnek |
|-------|-----|-------|
| `id` | UUID | "a1b2c3d4-..." |
| `tarih` | datetime | "2024-03-15 14:23:01" |
| `ilce` | string | "Çankaya" |
| `kategori` | string | "Altyapı" |
| `alt_kategori` | string | "Yol Bozukluğu" |
| `departman` | string | "Altyapı ve Teknik Hizmetler Dairesi" |
| `oncelik` | int | 2 |
| `oncelik_adi` | string | "Yüksek" |
| `durum` | string | "İşlemde" |
| `cozum_suresi_gun` | int | 7 |
| `sikayet_metni` | string | "Çankaya Atatürk Caddesi'nde..." |

---

## Neden 15.000?

| Boyut | Avantaj | Dezavantaj |
|-------|---------|------------|
| 5.000 | Hızlı eğitim | Az çeşitlilik, yüksek overfitting riski |
| **15.000** | Yeterli çeşitlilik, makul eğitim süresi | — |
| 50.000 | Daha iyi genelleme | Çok uzun eğitim süresi |

15.000 veri ile:
- 10 kategori × 1.500 şikayet/kategori
- Her alt kategori için ~300 örnek
- Eğitim seti ~10.800, test seti ~3.000

---

## Kod Akışı (Özet)

```python
class SikayetVerisiUretici:
    def uret(self, n=15000) -> pd.DataFrame:
        for i in range(n):
            1. Kategori ve alt kategori seç (ağırlıklı rastgele)
            2. İlçe seç (nüfus ağırlıklı)
            3. Uygun şablon listesinden bir şablon seç
            4. Şablonu doldur (sokak, süre, araç adları)
            5. Yazım stili uygula (giriş + kapanış)
            6. Gürültü ekle (yazım hataları, büyük harf vb.)
            7. Öncelik hesapla (base + anahtar kelime artışı)
            8. Tüm alanları bir satır olarak kaydet
        return DataFrame
```

---

## SMS Kısaltma Tablosu

Gerçekçilik için SMS dilini simüle eden kısaltma tablosu eklendi:

```python
SMS_KISALTMA = {
    "bir": ["1", "br"],
    "bu": ["bu", "bu"],
    "lütfen": ["lütfn", "ltfn", "plz", "pls"],
    "tamam": ["tmm", "tmmm"],
    # ... 30+ kısaltma
}
```

Bu sayede model, hem resmi hem de SMS diliyle yazılmış şikayetleri
doğru sınıflandırmayı öğrenir.
