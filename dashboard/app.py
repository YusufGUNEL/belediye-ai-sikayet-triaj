"""
BelediyeAI - Streamlit Dashboard
Şikayet analizi, toplu işlem ve istatistik sayfaları.

Çalıştırma: streamlit run dashboard/app.py
"""

import os
import sys
import json
import pandas as pd
import plotly.express     as px
import plotly.graph_objects as go
import streamlit          as st

# Proje kökü
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import (RAW_DATA_PATH, METRICS_PATH, EVAL_DIR, PROCESSED_DATA)

# ─── Sayfa Yapılandırması ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="BelediyeAI — Akıllı Şikayet Triaj Sistemi",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@500;600;700&display=swap');

/* ── GENEL TEMELLER ─────────────────────────────────────────────────── */
html, body, [data-testid="stApp"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #f8fafc !important;
    color: #1e293b !important;
}

[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.8) !important;
    backdrop-filter: blur(8px) !important;
}

/* ── SIDEBAR (MODERN DARK SLATE) ─────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: #0f172a !important;
    border-right: 1px solid rgba(255,255,255,0.05) !important;
    box-shadow: 10px 0 30px rgba(0,0,0,0.1) !important;
}

/* Sidebar Padding & Logo Area */
[data-testid="stSidebar"] > div:first-child {
    padding-top: 0 !important;
}

/* Navigasyon (Radio) Tasarımı */
[data-testid="stSidebar"] .stRadio > div {
    gap: 4px !important;
    padding: 0 12px !important;
}

[data-testid="stSidebar"] .stRadio label {
    background: transparent !important;
    border-radius: 8px !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    padding: 12px 16px !important;
    margin: 4px 12px !important;
    border: none !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
}

/* Zorunlu Beyaz Yazı (Readability Fix) */
[data-testid="stSidebar"] .stRadio label p {
    color: #ffffff !important;
    opacity: 0.8 !important;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255, 255, 255, 0.1) !important;
}

[data-testid="stSidebar"] .stRadio label:hover p {
    opacity: 1 !important;
    color: #ffffff !important;
}

/* Seçili Sayfa (Active State) */
[data-testid="stSidebar"] .stRadio input:checked + div label {
    background: rgba(99, 102, 241, 0.2) !important;
    border: 1px solid rgba(99, 102, 241, 0.4) !important;
}

[data-testid="stSidebar"] .stRadio input:checked + div label p {
    color: #ffffff !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Radio Noktalarını Tamamen Gizle (Click Engelsiz) */
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}

/* Sidebar "Sayfa Seç" Başlığını Gizle veya Küçült */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none !important;
}

/* ── BAŞLIKLAR & TİPOGRAFİ ─────────────────────────────────────────── */
h1, h2, h3 {
    font-family: 'Outfit', sans-serif !important;
    color: #0f172a !important;
    letter-spacing: -0.02em !important;
}

h1 { font-size: 1.8rem !important; font-weight: 700 !important; margin-bottom: 1.5rem !important; }
h2 { font-size: 1.3rem !important; font-weight: 600 !important; }

/* ── KARTLAR & METRİKLER ────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 20px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1) !important;
}

[data-testid="stMetricLabel"] p {
    color: #64748b !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}

[data-testid="stMetricValue"] {
    color: #0f172a !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
}

/* ── BUTONLAR (Indigo Accent) ────────────────────────────────────────── */
.stButton button {
    border-radius: 8px !important;
    padding: 0.5rem 1rem !important;
    font-weight: 600 !important;
    border: none !important;
    transition: all 0.2s !important;
}

.stButton button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    color: white !important;
    box-shadow: 0 4px 6px -1px rgba(79, 70, 229, 0.2) !important;
}

.stButton button[kind="primary"]:hover {
    box-shadow: 0 10px 15px -3px rgba(79, 70, 229, 0.4) !important;
    transform: translateY(-1px) !important;
}

/* ── TABLOLAR & EXPANDERS ────────────────────────────────────────────── */
[data-testid="stExpander"], .stDataFrame {
    border-radius: 12px !important;
    border: 1px solid #e2e8f0 !important;
    overflow: hidden !important;
}

/* ── ÖNCELİK ETİKETLERİ ──────────────────────────────────────────────── */
.priority-badge {
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
}

/* ── FOOTER ─────────────────────────────────────────────────────────── */
footer { display: none !important; }
.belediye-footer {
    margin-top: 60px;
    padding: 24px;
    border-top: 1px solid #e2e8f0;
    font-size: 0.8rem;
    color: #94a3b8;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ─── Yardımcı Fonksiyonlar ────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Model yükleniyor...")
def tahminleyici_yukle():
    try:
        from src.predictor import SikayetTahminleyici
        return SikayetTahminleyici()
    except Exception:
        return None

@st.cache_data(show_spinner="Veri yükleniyor...")
def veri_yukle():
    try:
        path = PROCESSED_DATA if os.path.exists(PROCESSED_DATA) else RAW_DATA_PATH
        df = pd.read_csv(path, parse_dates=["tarih"])
        return df
    except Exception:
        return None

@st.cache_data(show_spinner=False)
def metrikleri_yukle():
    try:
        with open(METRICS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def oncelik_renk_html(oncelik_adi: str) -> str:
    renk_map = {
        "Kritik":  "#d32f2f",
        "Yüksek":  "#f57c00",
        "Orta":    "#fbc02d",
        "Düşük":   "#388e3c",
    }
    renk = renk_map.get(oncelik_adi, "#999")
    return f'<span style="color:{renk}; font-weight:bold">{oncelik_adi}</span>'

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style="
    background: rgba(255,255,255,0.03);
    padding: 24px 20px;
    margin: -1rem -1rem 1.5rem -1rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
">
    <div style="font-family: 'Outfit', sans-serif; font-size:0.65rem; font-weight:700; 
                letter-spacing:0.15em; color:rgba(255,255,255,0.4); margin-bottom:4px;">T.C.</div>
    <div style="font-family: 'Outfit', sans-serif; font-size:1rem; font-weight:700; 
                color:#fff; line-height:1.2; letter-spacing:0.02em;">
        ANKARA BÜYÜKŞEHİR<br>BELEDİYESİ
    </div>
    <div style="font-size:0.75rem; color:#6366f1; font-weight:600;
                margin-top:10px; display:flex; align-items:center; gap:6px;">
        <span style="display:inline-block; width:8px; height:8px; background:#6366f1; border-radius:50%; box-shadow: 0 0 10px #6366f1;"></span>
        BelediyeAI v1.0
    </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    sayfa = st.radio(
        "Sayfa Seç",
        options=["Ana Sayfa", "Şikayet Analiz",
                 "Toplu İşlem", "İstatistikler",
                 "Model Performansı"],
        label_visibility="collapsed",
    )

    st.markdown("""
<div style="
    padding: 24px;
    margin-top: 40px;
    font-size: 0.75rem;
    color: rgba(255,255,255,0.4);
    border-top: 1px solid rgba(255,255,255,0.1);
">
    <div style="font-weight:700; margin-bottom:4px; color:rgba(255,255,255,0.6);">BelediyeAI v1.0</div>
    NLP Şikayet Triaj Sistemi<br>
    Ankara Büyükşehir Belediyesi
</div>
""", unsafe_allow_html=True)

# ─── Sayfa: Ana Sayfa ─────────────────────────────────────────────────────────
if sayfa == "Ana Sayfa":
    st.title("BelediyeAI — Akıllı Şikayet Triaj Sistemi")
    st.markdown(
        "<p style='color:#64748b; font-size:1.1rem; margin-top:-0.5rem; margin-bottom:2rem;'>"
        "NLP tabanlı şikayet yönetim modülü ile vatandaş taleplerini "
        "gerçek zamanlı olarak analiz edin ve yönlendirin.</p>",
        unsafe_allow_html=True,
    )

    df = veri_yukle()
    if df is not None:
        # Metrik Kartları
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("Toplam Şikayet", f"{len(df):,}")
        with col2: st.metric("Kategori", df["kategori"].nunique())
        with col3: st.metric("İlçe", df["ilce"].nunique())
        with col4: st.metric("Çözüm Oranı", f"%{(df['durum']=='Çözüldü').mean()*100:.0f}")

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

        # Genel Bakış Grafikleri (landing'i canlandırır)
        g_col1, g_col2 = st.columns([3, 2])
        with g_col1:
            st.subheader("Kategori Dağılımı")
            kat_sayim = df["kategori"].value_counts().reset_index()
            kat_sayim.columns = ["Kategori", "Sayı"]
            fig_kat = px.pie(
                kat_sayim, names="Kategori", values="Sayı", hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Set3,
            )
            fig_kat.update_traces(textposition="inside", textinfo="percent")
            fig_kat.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=300,
                                  legend=dict(font=dict(size=11)))
            st.plotly_chart(fig_kat, width='stretch')
        with g_col2:
            st.subheader("Öncelik Dağılımı")
            onc_sayim = df["oncelik_adi"].value_counts().reset_index()
            onc_sayim.columns = ["Öncelik", "Sayı"]
            renk_map_oncelik = {"Kritik": "#d32f2f", "Yüksek": "#f57c00",
                                "Orta": "#fbc02d", "Düşük": "#388e3c"}
            fig_onc = px.bar(
                onc_sayim, x="Sayı", y="Öncelik", orientation="h",
                color="Öncelik", color_discrete_map=renk_map_oncelik, text="Sayı",
            )
            fig_onc.update_layout(showlegend=False, height=300,
                                  margin=dict(l=0, r=0, t=0, b=0),
                                  yaxis_title=None, xaxis_title=None)
            st.plotly_chart(fig_onc, width='stretch')

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        # Son Şikayetler Tablosu
        with st.container():
            st.subheader("Son Gelen Şikayetler")
            son = df.sort_values("tarih", ascending=False).head(10)[
                ["tarih", "ilce", "kategori", "oncelik_adi", "durum", "sikayet_metni"]
            ].copy()
            son["tarih"] = son["tarih"].dt.strftime("%Y-%m-%d %H:%M")
            son["sikayet_metni"] = son["sikayet_metni"].str[:100] + "..."
            son.columns = ["Tarih", "İlçe", "Kategori", "Öncelik", "Durum", "Şikayet Metni"]
            st.dataframe(son, width='stretch', hide_index=True)
    else:
        st.warning("Veri bulunamadı. Lütfen önce `python run_pipeline.py` komutunu çalıştırın.")

# ─── Sayfa: Şikayet Analiz ────────────────────────────────────────────────────
elif sayfa == "Şikayet Analiz":
    st.title("Şikayet Analiz")
    st.markdown("Bir şikayet metni girin; sistem otomatik olarak kategorisini, "
                "önceliğini ve yönlendirileceği departmanı belirleyecektir.")

    tahminleyici = tahminleyici_yukle()
    if tahminleyici is None:
        st.error("Model bulunamadı. Önce `python run_pipeline.py` çalıştırın.")
        st.stop()

    ornek_metinler = {
        "Örnek seçin...": "",
        "Su Borusu Patlaması":
            "Çankaya Balgat mahallesinde Atatürk sokağındaki su borusu patlamış, su yola fışkırıyor.",
        "Otobüs Gecikmesi":
            "45 numaralı otobüs hattı 1 aydır sabah saatlerinde düzenli olarak 30-40 dakika gecikmektedir.",
        "Çöp Toplanmıyor":
            "Keçiören Etlik mahallesinde çöpler 2 haftadır toplanmıyor, koku ve sağlık sorunu oluşmaktadır.",
        "Oyun Parkı Hasarı":
            "Mamak mahallesindeki parkta çocuk oyun grubu kırık durumda, çocuklar oynayamıyor.",
    }
    secilen = st.selectbox("Örnek şikayet seç:", list(ornek_metinler.keys()))
    metin = st.text_area(
        "Şikayet metni:",
        value=ornek_metinler[secilen],
        height=130,
        placeholder="Şikayetinizi buraya yazın...",
    )

    col_btn, col_clear = st.columns([2, 1])
    with col_btn:
        analiz_et = st.button("Analiz Et", type="primary", width='stretch')

    if analiz_et and metin.strip():
        with st.spinner("Analiz ediliyor..."):
            sonuc = tahminleyici.tahmin_et(metin)

        st.divider()
        st.subheader("Analiz Sonuçları")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Kategori", sonuc["kategori"])

        with col2:
            st.metric("Departman", sonuc["departman"])

        with col3:
            st.metric("Öncelik Seviyesi", sonuc["oncelik_adi"])

        # Renkli öncelik rozeti — öncelik seviyesini görsel olarak vurgular
        onc_renk = sonuc["oncelik_renk"]
        st.markdown(
            f"<div style='margin:0.75rem 0 0.25rem 0; padding:12px 18px; "
            f"border-radius:10px; background:{onc_renk}1a; "
            f"border-left:6px solid {onc_renk}; color:{onc_renk}; "
            f"font-weight:700; font-size:0.95rem;'>"
            f"Öncelik: {sonuc['oncelik_adi']} &nbsp;·&nbsp; Seviye {sonuc['oncelik']}/4 "
            f"&nbsp;→&nbsp; {sonuc['departman']}</div>",
            unsafe_allow_html=True,
        )

        # Güven göstergesi
        if sonuc["guven"]:
            st.progress(sonuc["guven"],
                        text=f"Model Güveni: %{sonuc['guven']*100:.1f}")

        # Olasılık dağılımı
        if sonuc["sinif_olasiliklari"]:
            st.subheader("Kategori Olasılık Dağılımı")
            olas_df = pd.DataFrame(
                sonuc["sinif_olasiliklari"].items(),
                columns=["Kategori", "Olasılık"]
            ).sort_values("Olasılık", ascending=True)

            fig = px.bar(
                olas_df, x="Olasılık", y="Kategori",
                orientation="h",
                color="Olasılık",
                color_continuous_scale="Blues",
                text=olas_df["Olasılık"].apply(lambda x: f"%{x*100:.1f}"),
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, height=380,
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width='stretch')

        # Benzer şikayetler
        df = veri_yukle()
        if df is not None and "temiz_metin" in df.columns:
            st.subheader("Benzer Geçmiş Şikayetler")
            try:
                benzerler = tahminleyici.benzer_bul(metin, df, top_k=5)
                benzer_df = pd.DataFrame(benzerler)
                benzer_df["metin"] = benzer_df["metin"].str[:90] + "..."
                benzer_df.columns = ["Şikayet", "Kategori", "Öncelik", "Durum", "Benzerlik"]
                st.dataframe(benzer_df, width='stretch', hide_index=True)
            except Exception:
                pass

    elif analiz_et:
        st.warning("Lütfen bir şikayet metni girin.")

# ─── Sayfa: Toplu İşlem ───────────────────────────────────────────────────────
elif sayfa == "Toplu İşlem":
    st.title("Toplu Şikayet İşleme")
    st.markdown("CSV dosyası yükleyin; tüm şikayetler otomatik olarak analiz edilecektir.")

    tahminleyici = tahminleyici_yukle()
    if tahminleyici is None:
        st.error("Model bulunamadı. Önce `python run_pipeline.py` çalıştırın.")
        st.stop()

    st.subheader("CSV Formatı")
    st.code("sikayet_metni\n'Çankaya bölgesinde yol bozuk...'\n'Keçiören'de çöpler toplanmıyor...'")

    yuklu_dosya = st.file_uploader("CSV Dosyası Yükle", type=["csv"])

    if yuklu_dosya:
        df_yuklu = pd.read_csv(yuklu_dosya)
        if "sikayet_metni" not in df_yuklu.columns:
            st.error("CSV dosyasında 'sikayet_metni' sütunu bulunamadı.")
        else:
            st.info(f"{len(df_yuklu)} şikayet yüklendi.")
            st.dataframe(df_yuklu.head(5), width='stretch')

            if st.button("Tümünü Analiz Et", type="primary"):
                progress = st.progress(0, "Analiz başlıyor...")
                sonuclar = []
                for i, row in df_yuklu.iterrows():
                    s = tahminleyici.tahmin_et(str(row["sikayet_metni"]))
                    sonuclar.append({
                        "sikayet_metni": row["sikayet_metni"],
                        "tahmin_kategori":  s["kategori"],
                        "tahmin_departman": s["departman"],
                        "tahmin_oncelik":   s["oncelik_adi"],
                        "guven":            round(s["guven"] * 100, 1) if s["guven"] else None,
                    })
                    progress.progress((i + 1) / len(df_yuklu),
                                      f"İşleniyor: {i+1}/{len(df_yuklu)}")

                df_sonuc = pd.DataFrame(sonuclar)
                st.success("Analiz tamamlandı.")
                st.dataframe(df_sonuc, width='stretch')

                csv_bytes = df_sonuc.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button(
                    "Sonuçları İndir (CSV)",
                    data=csv_bytes,
                    file_name="sikayet_analiz_sonuclari.csv",
                    mime="text/csv",
                )

# ─── Sayfa: İstatistikler ─────────────────────────────────────────────────────
elif sayfa == "İstatistikler":
    st.title("Şikayet İstatistikleri")

    df = veri_yukle()
    if df is None:
        st.warning("Veri bulunamadı.")
        st.stop()

    # Filtreler
    with st.expander("Filtreler", expanded=False):
        col1, col2, col3 = st.columns(3)
        secili_ilceler   = col1.multiselect("İlçe", df["ilce"].unique())
        secili_katlar    = col2.multiselect("Kategori", df["kategori"].unique())
        secili_durumlar  = col3.multiselect("Durum", df["durum"].unique())

    df_f = df.copy()
    if secili_ilceler:  df_f = df_f[df_f["ilce"].isin(secili_ilceler)]
    if secili_katlar:   df_f = df_f[df_f["kategori"].isin(secili_katlar)]
    if secili_durumlar: df_f = df_f[df_f["durum"].isin(secili_durumlar)]

    # KPI kartları
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam", f"{len(df_f):,}")
    col2.metric("Kritik",
                f"{(df_f['oncelik_adi']=='Kritik').sum():,}",
                delta_color="inverse")
    col3.metric("Çözüm Oranı",
                f"%{(df_f['durum']=='Çözüldü').mean()*100:.1f}")
    ort_sure = df_f["cozum_suresi_gun"].dropna().mean()
    col4.metric("Ort. Çözüm Süresi", f"{ort_sure:.1f} gün" if pd.notna(ort_sure) else "—")

    st.divider()

    row1_col1, row1_col2 = st.columns(2)

    # Kategori dağılımı
    with row1_col1:
        st.subheader("Kategori Dağılımı")
        kat_sayim = df_f["kategori"].value_counts().reset_index()
        kat_sayim.columns = ["Kategori", "Sayı"]
        fig1 = px.pie(kat_sayim, names="Kategori", values="Sayı",
                      hole=0.4, color_discrete_sequence=px.colors.qualitative.Set3)
        fig1.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=320)
        st.plotly_chart(fig1, width='stretch')

    # Öncelik dağılımı
    with row1_col2:
        st.subheader("Öncelik Dağılımı")
        onc_sayim = df_f["oncelik_adi"].value_counts().reset_index()
        onc_sayim.columns = ["Öncelik", "Sayı"]
        renk_map = {
            "Kritik": "#d32f2f", "Yüksek": "#f57c00",
            "Orta":   "#fbc02d", "Düşük":  "#388e3c",
        }
        fig2 = px.bar(
            onc_sayim, x="Öncelik", y="Sayı",
            color="Öncelik",
            color_discrete_map=renk_map,
            text="Sayı",
        )
        fig2.update_layout(showlegend=False, height=320,
                           margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig2, width='stretch')

    # Zaman serisi
    st.subheader("Aylık Şikayet Trendi")
    df_f["ay_tarih"] = df_f["tarih"].dt.to_period("M").astype(str)
    trend = df_f.groupby(["ay_tarih", "kategori"]).size().reset_index(name="Sayı")
    fig3 = px.line(trend, x="ay_tarih", y="Sayı", color="kategori",
                   markers=True,
                   color_discrete_sequence=px.colors.qualitative.Set2)
    fig3.update_layout(height=380, legend_title="Kategori",
                       xaxis_title="Ay", yaxis_title="Şikayet Sayısı")
    st.plotly_chart(fig3, width='stretch')

    # İlçe bazlı
    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.subheader("İlçe Bazlı Şikayet Sayısı")
        ilce_sayim = df_f["ilce"].value_counts().head(10).reset_index()
        ilce_sayim.columns = ["İlçe", "Sayı"]
        fig4 = px.bar(ilce_sayim, x="Sayı", y="İlçe", orientation="h",
                      color="Sayı", color_continuous_scale="Blues")
        fig4.update_layout(height=360, showlegend=False,
                           margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig4, width='stretch')

    with row2_col2:
        st.subheader("Haftanın Günü Dağılımı")
        gun_order = ["Monday", "Tuesday", "Wednesday",
                     "Thursday", "Friday", "Saturday", "Sunday"]
        gun_tr    = {"Monday": "Pzt", "Tuesday": "Sal", "Wednesday": "Çar",
                     "Thursday": "Per", "Friday": "Cum",
                     "Saturday": "Cmt", "Sunday": "Paz"}
        gun_sayim = df_f["haftanin_gunu"].value_counts().reindex(gun_order).reset_index()
        gun_sayim.columns = ["Gün", "Sayı"]
        gun_sayim["Gün"] = gun_sayim["Gün"].map(gun_tr)
        fig5 = px.bar(gun_sayim, x="Gün", y="Sayı",
                      color="Sayı", color_continuous_scale="Purples",
                      text="Sayı")
        fig5.update_layout(height=360, showlegend=False,
                           margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig5, width='stretch')

# ─── Sayfa: Model Performansı ─────────────────────────────────────────────────
elif sayfa == "Model Performansı":
    st.title("Model Performans Raporu")
    st.markdown(
        "Bu sayfa, BelediyeAI sınıflandırıcısının **test seti** üzerindeki "
        "başarısını kapsamlı biçimde raporlar. Tüm metrikler, eğitimde hiç "
        "görülmemiş 3.000 şikayet üzerinden hesaplanmıştır."
    )

    metrikler = metrikleri_yukle()
    if metrikler is None:
        st.warning("Metrik dosyası bulunamadı. Önce `python run_pipeline.py` çalıştırın.")
        st.stop()

    # ── A. GENEL METRİK KARTLARI ──────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Genel Performans")

    acc  = metrikler.get("test_accuracy",    0)
    f1w  = metrikler.get("test_f1_weighted", 0)
    f1m  = metrikler.get("test_f1_macro",    0)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Test Doğruluğu (Accuracy)", f"%{acc*100:.2f}")
        st.caption("Aynı dağılımlı test setinde doğru tahmin oranı")
    with col2:
        st.metric("F1 — Ağırlıklı Ortalama", f"%{f1w*100:.2f}")
        st.caption("Sınıf büyüklüğüne göre ağırlıklı başarı ölçümü")
    with col3:
        st.metric("F1 — Makro Ortalama", f"%{f1m*100:.2f}")
        st.caption("Her kategoriyi eşit sayan ortalama (nadir sınıflar da önemli)")

    # CV F1 gerçek dünya tahmini
    karsilastirma_dosya_gp = os.path.join(EVAL_DIR, "model_karsilastirma.json")
    if os.path.exists(karsilastirma_dosya_gp):
        with open(karsilastirma_dosya_gp, encoding="utf-8") as f:
            k_gp = json.load(f)
        modeller = k_gp.get("modeller", {})
        cv_f1_degerler = [v["cv_f1_mean"] for v in modeller.values()
                          if v.get("cv_f1_mean") is not None]
        if cv_f1_degerler:
            ort_cv_f1 = sum(cv_f1_degerler) / len(cv_f1_degerler)
            st.info(
                f"**Çapraz Doğrulama (CV) Tahmini:** Ortalama 5-Fold CV F1 = "
                f"**%{ort_cv_f1*100:.1f}** — Bu değer, modelin hiç görmediği "
                f"gerçek dünya verilerindeki beklenen performansının en iyi tahminidir. "
                f"Test seti verileri eğitim verisiyle aynı dağılımdan olduğu için "
                f"test accuracy daha yüksek çıkar; CV daha muhafazakâr ve güvenilirdir."
            )

    # ── B. TP / FP / FN KAVRAM AÇIKLAMASI ────────────────────────────────────
    st.markdown("---")
    st.subheader("Temel Kavramlar: TP, FP, FN")

    st.markdown("""
<style>
.kavram-kart {
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 10px;
    font-size: 15px;
    line-height: 1.7;
    border-left: 6px solid;
    color: #1a1a1a !important;
}
.kavram-kart * { color: #1a1a1a !important; }
.tp-kart  { background:#a5d6a7 !important; border-color:#2e7d32; }
.fp-kart  { background:#ffcc80 !important; border-color:#e65100; }
.fn-kart  { background:#ef9a9a !important; border-color:#b71c1c; }
.kavram-baslik { font-size:17px; font-weight:800; margin-bottom:6px; }
.kavram-ornek  { font-family:monospace; font-size:13px;
                 background:rgba(0,0,0,0.12) !important; padding:4px 8px;
                 border-radius:4px; display:inline-block; margin:4px 0; }
</style>

<div class="kavram-kart tp-kart">
  <div class="kavram-baslik">TP — True Positive (Doğru Pozitif)</div>
  Sistem bir şikayeti <strong>doğru kategoriye</strong> yerleştirdi.<br>
  <span class="kavram-ornek">Gerçek: Temizlik &nbsp;|&nbsp; Tahmin: Temizlik &nbsp; (doğru)</span><br>
  <em>İdeal durum. Şikayet doğru birime, doğru öncelikle gönderildi.</em>
</div>

<div class="kavram-kart fp-kart">
  <div class="kavram-baslik">FP — False Positive (Yanlış Alarm)</div>
  Sistem bir şikayeti <strong>yanlış kategoride</strong> tahmin etti ve o kategoriye
  haksız yere atadı.<br>
  <span class="kavram-ornek">Gerçek: Ulaşım &nbsp;|&nbsp; Tahmin: Temizlik &nbsp; (yanlış)</span><br>
  <em>Temizlik birimi gereksiz yere meşgul edildi; aslında Ulaşım'a gitmesi gerekiyordu.</em>
</div>

<div class="kavram-kart fn-kart">
  <div class="kavram-baslik">FN — False Negative (Kaçırılan Şikayet)</div>
  Gerçek kategori olan bir şikayet sistemin <strong>gözünden kaçtı</strong> ve
  başka bir kategoriye yönlendirildi.<br>
  <span class="kavram-ornek">Gerçek: Temizlik &nbsp;|&nbsp; Tahmin: Ulaşım &nbsp; (yanlış)</span><br>
  <em>Temizlik birimi bu şikayeti hiç görmedi; sorumlu birim yanlış birim olarak atandı.</em>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
> **Precision (Kesinlik)** = TP / (TP + FP) — "Temizlik dediğimde ne kadarı gerçekten Temizlik?"
> **Recall (Duyarlılık)** = TP / (TP + FN) — "Gerçek Temizlik şikayetlerinin kaçını yakaladım?"
> **F1 Skoru** = 2 × Precision × Recall / (Precision + Recall) — İkisinin dengeli ortalaması
""")

    # ── C. SINIF BAZLI TP / FP / FN TABLOSU ──────────────────────────────────
    st.markdown("---")
    st.subheader("Sınıf Bazlı Detay — TP / FP / FN / Precision / Recall / F1")

    sinif_detay = metrikler.get("sinif_detay", {})
    if sinif_detay:
        detay_rows = []
        for sinif, d in sinif_detay.items():
            detay_rows.append({
                "Kategori":  sinif,
                "TP":        d.get("tp", 0),
                "FP":        d.get("fp", 0),
                "FN":        d.get("fn", 0),
                "Precision": round(d.get("precision", 0) * 100, 1),
                "Recall":    round(d.get("recall",    0) * 100, 1),
                "F1":        round(d.get("f1",        0) * 100, 1),
                "Destek":    d.get("support", 0),
            })
        df_detay = pd.DataFrame(detay_rows).set_index("Kategori")

        def f1_renk(val):
            if val >= 90:   return "background-color:#c8e6c9; color:#1b5e20"
            elif val >= 80: return "background-color:#fff9c4; color:#f57f17"
            else:           return "background-color:#ffcdd2; color:#b71c1c"

        styled = (
            df_detay.style
            .map(f1_renk, subset=["F1"])
            .format({
                "Precision": "{:.1f}%",
                "Recall":    "{:.1f}%",
                "F1":        "{:.1f}%",
            })
            .bar(subset=["TP"], color="#a5d6a7", vmin=0)
            .bar(subset=["FP"], color="#ffcc80", vmin=0)
            .bar(subset=["FN"], color="#ef9a9a", vmin=0)
        )
        st.dataframe(styled, width='stretch')
        st.caption(
            "F1 >= 90% iyi  &nbsp;|&nbsp;  F1 80-90% orta  &nbsp;|&nbsp;  "
            "F1 < 80% geliştirmeye ihtiyaç var  &nbsp;|&nbsp;  "
            "TP çubuğu yeşil / FP turuncu / FN kırmızı"
        )

    # ── D. İNTERAKTİF CONFUSION MATRIX ───────────────────────────────────────
    st.markdown("---")
    st.subheader("Confusion Matrix (Karışıklık Matrisi)")
    st.markdown(
        "Satırlar **gerçek** kategoriyi, sütunlar **tahmin edilen** kategoriyi "
        "gösterir. **Köşegen** üzerindeki hücreler doğru tahminleri (TP) temsil eder. "
        "Köşegen dışındaki hücreler hangi kategorilerin birbiriyle karışıp "
        "karışmadığını ortaya koyar."
    )

    cm_veri = metrikler.get("confusion_matrix", {})
    if cm_veri:
        labels  = cm_veri["labels"]
        cm_ham  = cm_veri["matrix"]
        cm_norm = cm_veri["matrix_norm"]

        gorsel_mod = st.radio(
            "Görünüm:",
            ["Ham Sayı", "Normalize (%)"],
            horizontal=True,
        )

        if gorsel_mod == "Ham Sayı":
            z_data  = cm_ham
            z_text  = [[str(v) for v in row] for row in cm_ham]
            colorsc = "Blues"
            title   = "Confusion Matrix — Ham Sayı"
        else:
            z_data  = cm_norm
            z_text  = [[f"%{v*100:.1f}" for v in row] for row in cm_norm]
            colorsc = "Greens"
            title   = "Confusion Matrix — Normalize (%)"

        import numpy as np
        z_arr = np.array(z_data)

        hover_texts = []
        for i, gercek in enumerate(labels):
            row_hover = []
            for j, tahmin in enumerate(labels):
                ham  = cm_ham[i][j]
                norm = cm_norm[i][j]
                row_hover.append(
                    f"<b>Gerçek:</b> {gercek}<br>"
                    f"<b>Tahmin:</b> {tahmin}<br>"
                    f"<b>Sayı:</b> {ham}<br>"
                    f"<b>Oran:</b> %{norm*100:.1f}"
                )
            hover_texts.append(row_hover)

        fig_cm = go.Figure(go.Heatmap(
            z=z_arr,
            x=labels,
            y=labels,
            text=z_text,
            texttemplate="%{text}",
            textfont={"size": 11},
            hovertext=hover_texts,
            hovertemplate="%{hovertext}<extra></extra>",
            colorscale=colorsc,
            showscale=True,
        ))
        fig_cm.update_layout(
            title=dict(text=title, font=dict(size=15, color="#1a1a1a")),
            xaxis=dict(title="Tahmin Edilen Kategori", tickangle=-35,
                       tickfont=dict(size=11)),
            yaxis=dict(title="Gerçek Kategori", autorange="reversed",
                       tickfont=dict(size=11)),
            height=560,
            margin=dict(l=10, r=10, t=60, b=10),
        )
        st.plotly_chart(fig_cm, width='stretch')

        # Köşegen skoru
        toplam    = sum(sum(r) for r in cm_ham)
        dogru     = sum(cm_ham[i][i] for i in range(len(labels)))
        st.caption(
            f"Köşegen (doğru tahminler): **{dogru:,}** / {toplam:,} "
            f"= **%{dogru/toplam*100:.1f}**"
        )

    # ── E. SINIF F1 İNTERAKTİF BAR CHART ─────────────────────────────────────
    st.markdown("---")
    st.subheader("Sınıf Bazlı F1 Skoru")
    st.markdown(
        "Her kategori için F1 skoru — hem yanlış alarm (FP) hem de kaçırılan "
        "şikayet (FN) hatalarını birden ölçen dengeli başarı göstergesi. "
        "**Yeşil çizgi** %85 hedef eşiğini gösterir."
    )

    if sinif_detay:
        f1_df = pd.DataFrame([
            {"Kategori": k, "F1 (%)": round(v["f1"] * 100, 2)}
            for k, v in sinif_detay.items()
        ]).sort_values("F1 (%)")

        f1_df["Renk"] = f1_df["F1 (%)"].apply(
            lambda x: "#388e3c" if x >= 90 else "#f57c00" if x >= 80 else "#d32f2f"
        )

        fig_f1 = px.bar(
            f1_df,
            x="F1 (%)", y="Kategori",
            orientation="h",
            text=f1_df["F1 (%)"].apply(lambda x: f"%{x:.1f}"),
            color="F1 (%)",
            color_continuous_scale=["#d32f2f", "#f57c00", "#388e3c"],
        )
        fig_f1.add_vline(
            x=85, line_dash="dash", line_color="green",
            annotation_text="%85 Hedef",
            annotation_position="top right",
            annotation_font_color="green",
        )
        fig_f1.update_traces(textposition="outside")
        fig_f1.update_layout(
            height=420,
            margin=dict(l=10, r=50, t=20, b=10),
            coloraxis_showscale=False,
            xaxis=dict(range=[0, 105], title="F1 Skoru (%)"),
        )
        st.plotly_chart(fig_f1, width='stretch')

    # ── F. MODEL KARŞILAŞTIRMA TABLOSU ────────────────────────────────────────
    st.markdown("---")
    st.subheader("Model Karşılaştırması")
    st.markdown(
        "Aynı eğitim verisi üzerinde 6 farklı algoritma denenmiş; en yüksek "
        "doğrulama F1 skoru alan model production için seçilmiştir."
    )

    karsilastirma_dosya = os.path.join(EVAL_DIR, "model_karsilastirma.json")
    if os.path.exists(karsilastirma_dosya):
        with open(karsilastirma_dosya, encoding="utf-8") as f:
            karsilastirma = json.load(f)

        en_iyi = karsilastirma.get("en_iyi_model", "")
        st.success(f"Seçilen Model: **{en_iyi}**")

        k_rows = []
        for isim, s in karsilastirma["modeller"].items():
            k_rows.append({
                "Model":         ("> " if isim == en_iyi else "   ") + isim,
                "Val Accuracy":  f"%{s.get('val_accuracy', 0)*100:.2f}" if s.get('val_accuracy') else "—",
                "Val F1":        f"%{s.get('val_f1', 0)*100:.2f}"       if s.get('val_f1')       else "—",
                "CV F1 (5-fold)":f"%{s.get('cv_f1_mean', 0)*100:.2f}"  if s.get('cv_f1_mean')  else "—",
            })
        df_k = pd.DataFrame(k_rows)

        def satir_rengi(row):
            if row["Model"].startswith(">"):
                return ["background-color:#e8f5e9; font-weight:bold"] * len(row)
            return [""] * len(row)

        styled_k = df_k.style.apply(satir_rengi, axis=1)
        st.dataframe(styled_k, width='stretch', hide_index=True)
        st.caption(
            "Val Accuracy/F1: Doğrulama setinde ölçülen başarı. "
            "CV F1: 5-Fold Cross-Validation ortalama F1 skoru "
            "(daha güvenilir genelleme göstergesi)."
        )

# ─── Global Footer ────────────────────────────────────────────────────────────
st.markdown("""
<div class="belediye-footer">
    <strong>T.C. Ankara Büyükşehir Belediyesi</strong><br>
    BelediyeAI Akıllı Şikayet Triaj Sistemi &nbsp;·&nbsp; v1.0 &nbsp;·&nbsp; 2026
</div>
""", unsafe_allow_html=True)
