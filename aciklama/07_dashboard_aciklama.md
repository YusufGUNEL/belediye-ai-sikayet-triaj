# dashboard/app.py — Streamlit Web Arayüzü

## Dosyanın Amacı

Tüm sistemi kullanıcı dostu bir web uygulamasına dönüştürür. Teknik bilgi
gerektirmeden şikayet analizi yapılabilir.

**Çalıştırma:**
```bash
streamlit run dashboard/app.py
```
Tarayıcı otomatik açılır: `http://localhost:8501`

---

## Kullanılan Teknolojiler

| Kütüphane | Neden? |
|-----------|--------|
| **Streamlit** | Python ile kolayca web uygulaması yazmak için. HTML/CSS bilgisi gerekmez. |
| **Plotly** | İnteraktif grafikler (hover, zoom, filtreleme destekli) |
| **pandas** | Tablo veri işleme |

---

## Sayfa Yapısı

Dashboard 3 sayfadan oluşur (sol kenar çubuğundan seçilir):

### Sayfa 1: Tekil Tahmin

Kullanıcı bir metin girer → sistem analiz eder → sonuç gösterilir.

**Arayüz bileşenleri:**
```
┌─────────────────────────────────────────────┐
│  Şikayet metnini yazın:                     │
│  ┌────────────────────────────────────────┐ │
│  │ "Çankaya'da su borusu patladı..."      │ │
│  └────────────────────────────────────────┘ │
│                    [Analiz Et]              │
├─────────────────────────────────────────────┤
│ KATEGORİ        DEPARTMAN        ÖNCELİK   │
│ Su-Kanalizasyon ASKİ                Kritik │
├─────────────────────────────────────────────┤
│ Güven Skoru: %94.2                          │
│ ████████████████████░░░░  0.942            │
├─────────────────────────────────────────────┤
│ Olasılık Dağılımı (bar chart)               │
├─────────────────────────────────────────────┤
│ Benzer Geçmiş Şikayetler (top 5)            │
└─────────────────────────────────────────────┘
```

**Kod (özet):**
```python
metin = st.text_area("Şikayet metnini yazın", height=150)
if st.button("Analiz Et"):
    tahminleyici = tahminleyici_yukle()
    sonuc = tahminleyici.tahmin_et(metin)

    col1, col2, col3 = st.columns(3)
    col1.metric("Kategori", sonuc["kategori"])
    col2.metric("Departman", sonuc["departman"])
    col3.metric("Öncelik", sonuc["oncelik_adi"])
```

---

### Sayfa 2: Toplu Analiz

CSV dosyası yüklenir → tüm şikayetler toplu olarak analiz edilir.

**Kullanım akışı:**
```
1. CSV yükle (sikayet_metni sütunu içermeli)
          │
          ▼
2. [Toplu Analiz Başlat] butonuna tıkla
          │
          ▼
3. İlerleme çubuğu gösterilir
   st.progress(i / len(df))
          │
          ▼
4. Sonuç tablosu indirilir (CSV formatında)
   "Kategori" ve "Öncelik" sütunları eklenmiş halde
```

---

### Sayfa 3: İstatistikler ve Metrikler

Sistemin genel performansını ve veri istatistiklerini gösterir.

**Gösterilen grafikler:**
1. **Kategori dağılımı** — 15.000 şikayetin kategorilere göre pie chart
2. **İlçe dağılımı** — Hangi ilçeden kaç şikayet geldi?
3. **Öncelik dağılımı** — Kritik/Yüksek/Orta/Düşük oranları
4. **Model metrikleri** — metrics.json'dan yüklenen F1, Accuracy değerleri
5. **Evaluation grafikleri** — Confusion matrix, F1 chart görüntüleri

---

## Performans Optimizasyonları

### @st.cache_resource — Model Önbellekleme

```python
@st.cache_resource(show_spinner="Model yükleniyor...")
def tahminleyici_yukle():
    from src.predictor import SikayetTahminleyici
    return SikayetTahminleyici()
```

**Neden?** Model yükleme işlemi 2-5 saniye sürer. Kullanıcı her sayfa
değiştirdiğinde yeniden yüklenmesini istemeyiz. `@st.cache_resource`
ile model bir kez yüklenir, tüm oturumda önbellekte tutulur.

### @st.cache_data — Veri Önbellekleme

```python
@st.cache_data(show_spinner="Veri yükleniyor...")
def veri_yukle():
    df = pd.read_csv(PROCESSED_DATA, parse_dates=["tarih"])
    return df
```

15.000 satırlık CSV her seferinde diskten okunmaz — önbelleğe alınır.

---

## Öncelik Renk Sistemi

```python
def oncelik_renk_html(oncelik_adi: str) -> str:
    renk_map = {
        "Kritik":  "#d32f2f",  # Kırmızı
        "Yüksek":  "#f57c00",  # Turuncu
        "Orta":    "#fbc02d",  # Sarı
        "Düşük":   "#388e3c",  # Yeşil
    }
```

Aynı renk kodları config.py'deki `ONCELIK_SEVIYELERI` ile tutarlıdır.

---

## CSS Özelleştirmesi

```python
st.markdown("""
<style>
    .priority-kritik  { background: #ffebee; border-left: 5px solid #d32f2f; }
    .priority-yuksek  { background: #fff3e0; border-left: 5px solid #f57c00; }
    .priority-orta    { background: #fffde7; border-left: 5px solid #fbc02d; }
    .priority-dusuk   { background: #e8f5e9; border-left: 5px solid #388e3c; }
    .category-card    { background: white; border-radius: 10px; box-shadow: ... }
</style>
""", unsafe_allow_html=True)
```

Her öncelik seviyesi için farklı arka plan rengi ve sol kenarlık ile
sonuçlar görsel olarak ayrışır.

---

## Sidebar (Sol Kenar Çubuğu)

```python
with st.sidebar:
    st.image("[Ankara Büyükşehir Belediyesi Logo URL]", width=120)
    st.title("BelediyeAI")
    st.selectbox("Sayfa Seç", ["Tekil Tahmin", "Toplu Analiz", "İstatistikler"])
```

---

## Sistem Gereksinimleri

Dashboard'u çalıştırmak için önce modellerin eğitilmiş olması gerekir:

```bash
# 1. Önce pipeline çalıştır (modelleri eğit)
python run_pipeline.py

# 2. Sonra dashboard başlat
streamlit run dashboard/app.py
```

Modeller yoksa dashboard hata vermez — "Model henüz yüklenmedi" uyarısı gösterir.
