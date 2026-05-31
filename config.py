"""
BelediyeAI - Proje Geneli Konfigürasyon Dosyası
Tüm sabit değerler, yollar ve parametreler burada tanımlanır.
"""

import os

# ─── Proje Kök Dizini ─────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Veri Yolları ─────────────────────────────────────────────────────────────
DATA_DIR          = os.path.join(BASE_DIR, "data")
RAW_DATA_PATH     = os.path.join(DATA_DIR, "raw",       "sikayetler.csv")
PROCESSED_DATA    = os.path.join(DATA_DIR, "processed", "sikayetler_islenmis.csv")

# ─── Model Yolları ────────────────────────────────────────────────────────────
MODEL_DIR            = os.path.join(BASE_DIR, "models", "saved")
CLASSIFIER_PATH      = os.path.join(MODEL_DIR, "kategori_siniflandirici.joblib")
VECTORIZER_PATH      = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
LABEL_ENCODER_PATH   = os.path.join(MODEL_DIR, "label_encoder.joblib")
PRIORITY_MODEL_PATH  = os.path.join(MODEL_DIR, "oncelik_modeli.joblib")
FEATURE_NAMES_PATH   = os.path.join(MODEL_DIR, "feature_names.joblib")

# ─── Değerlendirme Yolları ────────────────────────────────────────────────────
EVAL_DIR              = os.path.join(BASE_DIR, "evaluation")
CONFUSION_MATRIX_PATH = os.path.join(EVAL_DIR, "confusion_matrix.png")
METRICS_PATH          = os.path.join(EVAL_DIR, "metrics.json")
FEATURE_IMP_PATH      = os.path.join(EVAL_DIR, "feature_importance.png")
SINIF_F1_PATH         = os.path.join(EVAL_DIR, "sinif_f1.png")
ONCELIK_CM_PATH       = os.path.join(EVAL_DIR, "oncelik_cm.png")
OGRENME_EGRISI_PATH   = os.path.join(EVAL_DIR, "ogrenme_egrisi.png")

# ─── Veri Üretimi Parametreleri ───────────────────────────────────────────────
DATA_SIZE   = 15000
RANDOM_SEED = 42
TEST_SIZE   = 0.20
VAL_SIZE    = 0.10

# ─── Kategoriler ve Departmanlar ──────────────────────────────────────────────
KATEGORILER = {
    "Altyapı": {
        "departman": "Altyapı ve Teknik Hizmetler Dairesi",
        "alt_kategoriler": [
            "Yol Bozukluğu", "Kaldırım Sorunu", "Rögar Kapağı",
            "Asfalt Çökmesi", "Köprü Hasarı"
        ],
        "base_oncelik": 2,
    },
    "Ulaşım": {
        "departman": "Ulaşım Daire Başkanlığı",
        "alt_kategoriler": [
            "Otobüs Gecikmesi", "Durak Sorunu", "Yol İşaretleme",
            "Trafik Lambası", "Park İhlali"
        ],
        "base_oncelik": 3,
    },
    "Çevre": {
        "departman": "Çevre Koruma ve Kontrol Dairesi",
        "alt_kategoriler": [
            "Hava Kirliliği", "Gürültü Kirliliği", "Su Kirliliği",
            "Kaçak Yapı", "Ağaç Kesimi"
        ],
        "base_oncelik": 3,
    },
    "Temizlik": {
        "departman": "Temizlik İşleri Müdürlüğü",
        "alt_kategoriler": [
            "Çöp Toplanmıyor", "Konteyner Sorunu", "Cadde Temizliği",
            "İzmarit", "Haşere"
        ],
        "base_oncelik": 3,
    },
    "Park-Bahçe": {
        "departman": "Park ve Bahçeler Müdürlüğü",
        "alt_kategoriler": [
            "Oyun Alanı Hasarı", "Çim Biçilmiyor", "Banklar Kırık",
            "Sulama Sorunu", "Ağaç Budama"
        ],
        "base_oncelik": 4,
    },
    "Zabıta": {
        "departman": "Zabıta Müdürlüğü",
        "alt_kategoriler": [
            "İşgal", "Seyyar Satıcı", "Gürültü",
            "Ruhsatsız İşletme", "Evcil Hayvan"
        ],
        "base_oncelik": 3,
    },
    "Su-Kanalizasyon": {
        "departman": "ASKİ Genel Müdürlüğü",
        "alt_kategoriler": [
            "Su Kesintisi", "Kanalizasyon Taşması", "Boru Patlaması",
            "Pis Koku", "Sızıntı"
        ],
        "base_oncelik": 1,
    },
    "İmar-Ruhsat": {
        "departman": "İmar ve Şehircilik Dairesi",
        "alt_kategoriler": [
            "Kaçak İnşaat", "Ruhsatsız Tadilat", "İmar İhlali",
            "Bina Yıkımı", "Kentsel Dönüşüm"
        ],
        "base_oncelik": 3,
    },
    "Sosyal Hizmetler": {
        "departman": "Sosyal Hizmetler Müdürlüğü",
        "alt_kategoriler": [
            "Yaşlı Bakım", "Engelli Hizmet", "Yoksulluk Yardımı",
            "Çocuk Hizmeti", "Burs"
        ],
        "base_oncelik": 4,
    },
    "Aydınlatma": {
        "departman": "Elektrik ve Aydınlatma Müdürlüğü",
        "alt_kategoriler": [
            "Sokak Lambası", "Park Aydınlatması", "Arıza",
            "Kablo Sorunu", "Tasarruf"
        ],
        "base_oncelik": 2,
    },
}

# ─── Öncelik Seviyeleri ───────────────────────────────────────────────────────
ONCELIK_SEVIYELERI = {
    1: {"ad": "Kritik",  "renk": "#d32f2f"},
    2: {"ad": "Yüksek",  "renk": "#f57c00"},
    3: {"ad": "Orta",    "renk": "#fbc02d"},
    4: {"ad": "Düşük",   "renk": "#388e3c"},
}

# ─── Kritik Anahtar Kelimeler (öncelik artırıcı) ──────────────────────────────
KRITIK_KELIMELER = [
    "patlama", "yangın", "tehlike", "acil", "çöküş", "elektrik çarpma",
    "yaralı", "kaza", "hasar", "boru patlad", "fışkır", "taştı", "tehlikeli",
]
YUKSEK_KELIMELER = [
    "su kesinti", "boru", "kanalizasyon", "sarkmış", "kırılmış",
    "devrilme", "yıkılma", "uzun süredir", "aylardır",
]

# ─── Ankara İlçeleri (nüfus ağırlıklı) ───────────────────────────────────────
ILCELER = {
    "Çankaya":       0.18,
    "Keçiören":      0.17,
    "Mamak":         0.13,
    "Yenimahalle":   0.12,
    "Altındağ":      0.08,
    "Sincan":        0.07,
    "Etimesgut":     0.07,
    "Pursaklar":     0.03,
    "Gölbaşı":       0.03,
    "Polatlı":       0.02,
    "Beypazarı":     0.02,
    "Nallıhan":      0.01,
    "Güdül":         0.01,
    "Haymana":       0.01,
    "Kalecik":       0.01,
    "Kızılcahamam":  0.01,
    "Bala":          0.01,
    "Çamlıdere":     0.005,
    "Şereflikoçhisar": 0.005,
    "Akyurt":        0.005,
}

# ─── Şikayet Durumları ────────────────────────────────────────────────────────
DURUMLAR          = ["Beklemede", "İnceleniyor", "İşlemde", "Çözüldü", "Reddedildi"]
DURUM_AGIRLIKLARI = [0.20, 0.15, 0.25, 0.30, 0.10]

# Çözüm süresi (gün) önceliğe göre (min, max)
COZUM_SURESI = {1: (1, 3), 2: (3, 10), 3: (7, 30), 4: (15, 90)}
