# src/predictor.py — Tahmin (Inference) Modülü

## Dosyanın Amacı

Eğitim tamamlandıktan sonra, **gerçek bir şikayet geldiğinde** bu modül
devreye girer. Kaydedilmiş modeli ve vektörizatörü yükler, gelen metni
saniyeler içinde sınıflandırır.

Bu dosya "üretim" (production) modülüdür — eğitimle hiçbir ilgisi yok,
sadece tahmin yapar.

---

## Tahmin Pipeline'ı

```
Kullanıcı metni girer
"Çankaya'da su borusu patladı, yol sular altında"
        │
        ▼  metin_temizle()  ← preprocessor.py'den
"çankaya su boru patlad yol sular altında"
        │
        ▼  onisleyici.transform()  ← TF-IDF matrise çevir
[0, 0, 0.23, 0, 0.41, ...]  ← 50.000 boyutlu vektör
        │
        ├──▶ siniflandirici.predict()      → "Su-Kanalizasyon"
        │    siniflandirici.predict_proba() → [0.02, 0.01, ..., 0.94, ...]
        │
        └──▶ oncelik_modeli.predict()      → 1 (Kritik)
        │
        ▼
{
  "kategori":    "Su-Kanalizasyon",
  "departman":   "ASKİ Genel Müdürlüğü",
  "oncelik":     1,
  "oncelik_adi": "Kritik",
  "oncelik_renk":"#d32f2f",
  "guven":       0.942,
  "sinif_olasiliklari": {
    "Altyapı": 0.023,
    "Çevre": 0.008,
    ...
    "Su-Kanalizasyon": 0.942,
    ...
  }
}
```

---

## SikayetTahminleyici Sınıfı

### `__init__` — Model Yükleme

```python
class SikayetTahminleyici:
    def __init__(self):
        self.onisleyici      = MetinOnIsleyici.yukle()       # TF-IDF + encoder
        self.siniflandirici  = joblib.load(CLASSIFIER_PATH)  # En iyi kategori modeli
        self.oncelik_modeli  = joblib.load(PRIORITY_MODEL_PATH)  # Öncelik modeli
```

Modeller `.joblib` dosyalarından yüklenir. Bu işlem bir kez yapılır;
sonraki tahminler için tekrar yüklenmez (dashboard'da `@st.cache_resource`
ile önbelleğe alınır).

---

### `tahmin_et` — Tek Şikayet Tahmini

```python
def tahmin_et(self, metin: str) -> dict:
```

**Adımlar:**
1. Metni temizle (`metin_temizle`)
2. TF-IDF matrise çevir (`transform`)
3. Kategori tahmin et (`predict`)
4. Kategori etiketi çöz (`decode_labels`)
5. Departman bilgisini config'den al
6. Olasılık dağılımı hesapla (`predict_proba`)
7. Güven skoru = maksimum olasılık
8. Öncelik tahmin et (`oncelik_modeli.predict`)
9. Öncelik 1-4 arasına kısıtla (`max(1, min(4, oncelik))`)
10. Tüm sonuçları dict olarak döndür

**Döndürülen dict:**
| Alan | Tip | Açıklama |
|------|-----|---------|
| `kategori` | str | "Temizlik", "Altyapı" vb. |
| `departman` | str | İlgili belediye birimi |
| `oncelik` | int | 1=Kritik, 2=Yüksek, 3=Orta, 4=Düşük |
| `oncelik_adi` | str | "Kritik", "Yüksek", "Orta", "Düşük" |
| `oncelik_renk` | str | Hex renk kodu (dashboard için) |
| `guven` | float | 0.0-1.0 arası güven skoru |
| `sinif_olasiliklari` | dict | Her kategori için olasılık |

---

### `toplu_tahmin` — Çoklu Tahmin

```python
def toplu_tahmin(self, metinler: list[str]) -> list[dict]:
    return [self.tahmin_et(m) for m in metinler]
```

Dashboard'daki "Toplu Analiz" sayfasında, CSV yüklendiğinde
her satır bu metotla işlenir.

---

### `benzer_bul` — Benzer Şikayet Arama

```python
def benzer_bul(self, metin: str, df, top_k: int = 5) -> list[dict]:
```

**Ne yapar?** Yeni şikayete en benzer geçmiş 5 şikayeti bulur.

**Yöntem:** Cosine Similarity (kosinüs benzerliği)

```python
from sklearn.metrics.pairwise import cosine_similarity

sorgu_vec  = onisleyici.transform([temiz_metin])     # 1 × 50.000
corpus_vec = onisleyici.transform(df["temiz_metin"]) # N × 50.000

# Her geçmiş şikayetle benzerlik hesapla
benzerlikler = cosine_similarity(sorgu_vec, corpus_vec)[0]  # N sayı

# En benzer 5'i seç
top_5 = np.argsort(benzerlikler)[-5:][::-1]
```

**Cosine Similarity nedir?**
İki vektör arasındaki açının kosinüsü. 0 = tamamen farklı, 1 = özdeş.
Metin uzunluğuna bağımsız çalışır — kısa ve uzun metinleri adil karşılaştırır.

**Döndürülenler:**
```python
[
  {
    "metin":       "Çankaya Balgat'ta su boru patlak...",
    "kategori":    "Su-Kanalizasyon",
    "oncelik_adi": "Kritik",
    "durum":       "Çözüldü",
    "benzerlik":   0.873,
  },
  ...  # top_k adet
]
```

---

## CLI — Komut Satırı Testi

```python
if __name__ == "__main__":
    tahminleyici = SikayetTahminleyici()
    test_metinler = [
        "Çankaya Balgat mahallesinde su borusu patlamış...",
        "Keçiören Etlik'teki çöpler 2 haftadır toplanmıyor...",
        ...
    ]
    for metin in test_metinler:
        sonuc = tahminleyici.tahmin_et(metin)
        print(f"Kategori: {sonuc['kategori']}")
        print(f"Öncelik:  {sonuc['oncelik_adi']}")
        print(f"Güven:    %{sonuc['guven']*100:.1f}")
```

Çalıştırmak için:
```bash
python src/predictor.py
```

---

## Öncelik Güvenliği

```python
oncelik = max(1, min(4, oncelik))
```

Model bazen 0 veya 5 gibi beklenmeyen değer üretebilir. Bu satır önceliği
her zaman 1-4 arasına kısıtlar.

---

## Bağımlılıklar

Bu modül aşağıdaki dosyaların var olmasını gerektirir:
```
models/saved/
├── kategori_siniflandirici.joblib  ← ZORUNLU
├── oncelik_modeli.joblib           ← isteğe bağlı (yoksa base_oncelik kullanılır)
├── tfidf_vectorizer.joblib         ← ZORUNLU
├── char_vectorizer.joblib          ← ZORUNLU
└── label_encoder.joblib            ← ZORUNLU
```

Bu dosyalar yoksa (`FileNotFoundError`) önce `python run_pipeline.py` çalıştırılmalıdır.
