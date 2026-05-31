"""
BelediyeAI - Türkçe Metin Ön İşleme Modülü
──────────────────────────────────────────
Adımlar:
  1. Türkçe küçük harf dönüşümü  (İ→i, I→ı, Ç→ç, Ğ→ğ hatası olmadan)
  2. URL / e-posta kaldırma
  3. Sayısal ifade normalleştirme  (3 → sayi)  ← noktalama'dan önce!
  4. Noktalama ve özel karakter temizleme
  5. Uzayan karakter normalleştirme (çooook → çook)
  6. Gereksiz boşluk temizleme
  7. Türkçe stopword kaldırma + kısa token filtresi (tek karakter düşürülür)
TF-IDF vektörizasyon ve label encoding.
"""

import re
import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (PROCESSED_DATA, VECTORIZER_PATH, LABEL_ENCODER_PATH,
                    FEATURE_NAMES_PATH, MODEL_DIR, RANDOM_SEED,
                    TEST_SIZE, VAL_SIZE)

# ─── Türkçe Stopword Listesi ──────────────────────────────────────────────────
# BEŞ BÖLÜM:
#   1) Dilbilgisi / bağlaçlar / zamirler
#   2) Selamlama cümleleri  ("Merhaba,", "Vallahi arkadaş," vb.)
#   3) Kapanış cümleleri    ("Saygılarımla arz ederim.", "Teşekkürler." vb.)
#   4) Talep & kurumsal dil ("talep ediyorum", "gereğinin yapılmasını" vb.)
#   5) Dolgu / SMS kelimeleri ("yani", "işte", "slm", "plz" vb.)
#
# ÖNEMLİ — Buraya EKLENMEYENLER (öncelik sinyali taşıdığı için):
#   acil, tehlikeli, tehlike, patlama, yangın, yaralı, kaza, acilen

TR_STOPWORDS = {

    # ── 1. DİLBİLGİSİ / BAĞLAÇLAR / ZAMİRLER ─────────────────────────────
    # Anlam taşımayan işlev kelimeleri
    "bir", "bu", "şu", "o", "ve", "veya", "ile", "için", "ama", "fakat",
    "da", "de", "ne", "ki", "gibi", "kadar", "daha", "az", "en",
    "her", "hiç", "zaten", "çünkü", "ise", "ya", "eğer", "hem",
    "mı", "mi", "mu", "mü",
    # Kişi zamirleri
    "ben", "sen", "biz", "siz", "onlar", "bana", "sana", "ona",
    "bize", "size", "onlara", "bunlar", "şunlar",
    # Yer zarfları
    "burada", "şurada", "orada", "buraya", "şuraya", "oraya",
    "buradan", "şuradan", "oradan",
    # Sıklık / zaman zarfları (sınıflandırma bilgisi taşımaz)
    "hep", "hepsi", "daima", "sürekli", "sık", "sıkça",
    "zaman", "zaman zaman", "arada", "arasıra",
    # Miktar zarfları
    "çok", "biraz", "oldukça", "epey", "fazla", "pek",
    # Diğer bağlaç / edat
    "artık", "bile", "dahi", "yalnız", "sadece", "ancak",
    "üzere", "rağmen", "karşın", "göre", "doğru", "karşı",
    "nasıl", "neden", "niçin", "hangi", "kaçı", "kaç", "kez",

    # ── 2. SELAMLAMA / GİRİŞ CÜMLELERİ ───────────────────────────────────
    # data_generator.py → STIL_GIRISLER içindeki tüm ifadelerden türeyen tokenler

    # Resmi giriş: "Sayın yetkili,", "İlgili makama,", "Belediye şikayet hattına..."
    "sayın", "yetkili", "ilgili", "makama", "makam",
    "hattına", "hattı", "bildirim", "bildirmek",

    # Yarı resmi giriş: "Merhaba,", "İyi günler,", "Bilgi vermek istiyorum,"
    "merhaba", "iyi", "günler", "günaydın",
    "bilgi", "vermek", "sormak", "öğrenmek",

    # Samimi giriş: "Merhaba ya,", "Selam,", "Vallahi arkadaş,", "Yav be,"
    "selam", "selamlar",
    "vallahi", "valla", "yaw", "yav", "bea",
    "arkadaş", "dostlar", "kardeş",
    "şunu", "şey", "işte",

    # Sinirli giriş: "ARTIK YETER!", "Bu nasıl bir hizmet?!", "Bıktık artık!", "Sabır taşı çatlıyor!"
    "yeter", "bıktık", "bezdik",
    "sabır", "taşı", "çatlıyor", "tükendi",

    # Umutsuz giriş: "Allah rızası için,", "Çok zor durumdayız,", "Elimizden bir şey gelmiyor,"
    "allah", "rızası",
    "durumdayız", "durumdayım", "zordayız",
    "elimizden", "çaresiziz",

    # Kısa giriş: "Kısaca:", "Özetle:"
    "kısaca", "özetle", "kısaca",

    # SMS giriş: "slm", "mrb", "ya"
    "slm", "mrb",

    # ── 3. KAPANIS / TEŞEKKÜR CÜMLELERİ ──────────────────────────────────
    # data_generator.py → STIL_KAPANISLAR içindeki tüm ifadelerden türeyen tokenler

    # Resmi kapanış: "Gereğinin yapılmasını saygılarımla arz ederim."
    #                "İlgili birimin en kısa sürede harekete geçmesini bekliyorum."
    #                "Bilgilerinize arz ederim."
    "saygılarımla", "arz", "ederim",
    "gereğinin",
    "kavuşturulmasını", "kavuşturulması",
    "birimin", "harekete", "geçmesini",
    "bilgilerinize",

    # Yarı resmi kapanış: "Yardımcı olursanız sevinirim, teşekkürler."
    #                      "Umarım ilgilenilir, iyi çalışmalar."
    "teşekkür", "teşekkürler", "teşekkederim",
    "yardımcı", "olursanız", "sevinirim",
    "umarım", "ilgilenilir",
    "çalışmalar",

    # Samimi kapanış: "Hayırlı işler.", "Çok makbule geçer.", "Çözerseniz iyi olur ya."
    "hayırlı", "işler",
    "makbule", "geçer",
    "çözerseniz",

    # Sinirli kapanış: "SABIR KALMADI! Bir şeyler yapın!", "Bu kabul edilemez, çözüm istiyorum derhal!"
    #                  "Artık savcılığa şikayet edeceğim."
    "kalmadı", "kalmadi",
    "yapın", "yapin",
    "kabul", "edilemez",
    "derhal", "hemen",
    "savcılığa", "savcıya",
    "edeceğim", "edeceğiz",

    # Umutsuz kapanış: "Yorulduk gerçekten...", "Ne zaman biter bu çile...", "Çaresiziz, lütfen..."
    "yorulduk", "yordum", "yoruldum",
    "gerçekten",
    "biter", "bitecek",
    "çile",

    # Kısa kapanış: "Bakılsın.", "Çözüm bekliyorum.", "Ne zaman?"
    "bakılsın",

    # SMS kapanış: "lütfn bakın", "bi baksanız ya", "ne zaman düzlcek", "acl", "plz"
    "lütfn", "lütfen",
    "baksanız", "baksın",
    "düzlcek",
    "plz", "pls",

    # ── 4. TALEP & KURUMSAL DİL ────────────────────────────────────────────
    # Her şikayette tekrar eden, kategori ayırt etmeyen ifadeler

    # Fiil/istek ifadeleri
    "talep", "ediyorum", "istiyorum", "bekliyorum", "rica",
    "diliyorum", "umuyorum",
    # Mazeret ve açıklama kalıpları
    "olan", "olarak", "olup", "olmak", "olması",
    "edilmesi", "yapılması", "giderilmesi",
    "çözülmesini", "giderilmesini", "yapılmasını", "bakılmasını",
    "gönderilmesini", "incelenmesini", "denetlenmesini",
    "sağlanmasını", "tamamlanmasını", "teslim",
    # Durum bildirme kalıpları
    "durumda", "durumdadır", "hale", "gelmiştir", "bulunmaktadır",
    "yaşanmaktadır", "görülmektedir", "devam", "etmektedir",
    "mevcuttur", "söz", "konusudur",
    # Açıklama kalıpları
    "belirtmek", "haberdar", "etmek", "bilgiye",
    "gerekmektedir", "lazım", "gerek", "şart",
    # Süre/nitelik sıfatları (içerik değil biçim)
    "kısa", "sürede", "ivediyle", "ivedi", "vakit", "kaybetmeden",
    # Kurum adları (şikayet metninin içeriğiyle ilgisiz)
    "belediye", "belediyesi", "belediyemiz",
    "birim", "birimi", "daire", "dairesi",
    "müdürlük", "müdürlüğü",
    "personel", "görevli", "yetkili", "makam",
    "vatandaş", "vatandaşı", "sakin", "halk",

    # ── 5. DOLGU / SMS / TEKRAR KELİMELERİ ───────────────────────────────
    # Konuşma dilindeki anlamsız dolgu kelimeleri

    # Dolgu kelimeleri
    "yani", "falan", "filan", "filen", "vesaire",
    "neyse", "tamam", "olsun", "evet", "hayır",
    "tabii", "tabiki", "elbette",
    # SMS kısaltmaları
    "mrb", "slm", "plz", "pls", "lütfn", "tşk",
    # Tekrar eden bağlaçlar
    "de", "da", "ki", "ne", "ya",
    # Zaman / gün adları (kategori bilgisi taşımaz)
    "sabah", "akşam", "gece", "gündüz",
    "bugün", "dün", "yarın", "haftaya",
    "geçen", "önce", "sonra", "şimdi", "henüz",
    # Konum belirteçleri (şablonlar zaten doldurduğundan tekrarlı)
    "mahalle", "mahallesinde", "mahallemiz",
    "ilçe", "ilçesinde",
    "sokak", "cadde", "bulvar",

    # ── 6. EK STOPWORD'LER (sosyal medya / emoji ifadeleri) ────────────────
    # Emoji metinleşmeleri ve sosyal medya dili
    "hashtag", "mention", "retweet", "beğeni", "paylaş",
    # Genel şikayet dolgu ifadeleri
    "lütfen", "rica", "acaba", "herhalde", "sanırım", "galiba",
    "belki", "olabilir", "olabilirdi", "olabilecek",
    # Miktar ve derece zarfları (bilgi taşımaz)
    "biraz", "oldukça", "epey", "hayli", "pek", "gayet",
    "son", "derece", "kadar", "kadarki",
    # Yaygın kalıp başlıkları
    "konu", "konusu", "başlık", "şikayet",
    # Tekrar kalıpları
    "aynı", "benzer", "böyle", "şöyle", "öyle",
    # Ek zaman ifadeleri
    "bugünlerde", "şu", "an", "itibariyle", "itibarıyla",
    "her", "gün", "hafta", "ay", "yıl",
    # Ek kişi ifadeleri
    "biri", "birisi", "kimse", "herkes",
    # Ek yazım kalıpları (öncelik sinyali taşıyan "acil", "tehlikeli" vb. burada YOK)
    "kısaca", "özetle", "kisaca",
}

# ─── Türkçe Karakter Dönüşüm Tablosu ─────────────────────────────────────────
# Ç→ç ve Ğ→ğ dahil edildi (eksik olunca "Çankaya"→"ankaya" gibi hatalar çıkıyordu)
TR_LOWER_MAP = str.maketrans("ABCDEFGHIİJKLMNOÖPRSŞTUÜVYZÇĞ",
                              "abcdefghıijklmnoöprsştuüvyzçğ")

def tr_lowercase(metin: str) -> str:
    """Python .lower() yerine Türkçe-uyumlu küçük harf dönüşümü.
    Örnek: 'I'.lower() → 'i'  (yanlış), tr_lowercase('I') → 'ı' (doğru)
    """
    return metin.translate(TR_LOWER_MAP)


# ─── Yardımcı Temizleme Fonksiyonları ────────────────────────────────────────

def html_temizle(metin: str) -> str:
    """HTML etiketlerini ve HTML özel karakterlerini kaldırır.

    Neden? Bazı şikayetler web formundan geldiğinde <br>, <p>, &nbsp; gibi
    HTML artıkları içerir. Bunlar TF-IDF'te anlamsız tokenlar üretir.
    Örnek: '<p>Merhaba &amp; iyi günler</p>' → 'Merhaba  iyi günler'
    """
    metin = re.sub(r"<[^>]+>", " ", metin)          # <br>, <p>, <div> vb.
    metin = re.sub(r"&[a-zA-Z]{2,6};", " ", metin)  # &nbsp;, &amp;, &lt; vb.
    metin = re.sub(r"&#\d+;", " ", metin)            # &#160;, &#8217; vb.
    return metin


def emoji_kaldir(metin: str) -> str:
    """Emoji ve Unicode sembollerini boşlukla değiştirir.

    Türkçe karakterler U+0000–U+024F aralığındadır (Basic Latin +
    Latin Extended-A/B). Bu aralık dışındaki her karakter emoji veya
    özel sembol olarak kabul edilip kaldırılır.
    Örnek: 'Yol bozuk (emoji) acil!' -> 'Yol bozuk  acil!'
    """
    return re.sub(r"[^\u0000-\u024F\s]", " ", metin)


def sosyal_medya_temizle(metin: str) -> str:
    """@kullanıcı adları, #hashtag ve URL kısaltmalarını kaldırır.

    Sosyal medya kanalından gelen şikayetlerde sıkça görülür.
    Örnek: '@belediye #yolsorunu' → '  '
    """
    metin = re.sub(r"@\w+", " ", metin)   # @kullanıcı
    metin = re.sub(r"#\w+", " ", metin)   # #hashtag
    return metin


def noktalama_normalize(metin: str) -> str:
    """Birden fazla noktalama işaretini tek karaktere indirger.

    Neden? '!!!', '???', '...' gibi ifadeler tek token olarak daha
    anlamlıdır, ama noktalama zaten ADIM 4'te kaldırıldığından
    bu adım ADIM 4 öncesinde çağrılır — yani bu fonksiyon ham metinde çalışır.
    Örnek: 'Yeter!!!!' → 'Yeter!' | 'Ne??' → 'Ne?'
    """
    metin = re.sub(r"!{2,}", "!", metin)
    metin = re.sub(r"\?{2,}", "?", metin)
    metin = re.sub(r"\.{3,}", "...", metin)
    metin = re.sub(r"-{2,}", "-", metin)
    return metin


# ─── Yardımcı Normalleştirme Fonksiyonları ────────────────────────────────────

def sayi_normalize(metin: str) -> str:
    """Metin içindeki tüm rakam dizilerini 'sayi' etiketiyle değiştirir.

    Neden? '3 gündür', '5 kez' gibi ifadelerdeki sayılar sınıflandırma için
    anlam taşımaz; sadece TF-IDF boyutunu artırır.
    Not: Küçük harf 'sayi' kullanılır — çünkü bu adım küçük harf dönüşümünden
    sonra, noktalama regex'inden ÖNCE çalışır.
    Örnek: '3 aydır boru patlak 5 noktada' → 'sayi aydır boru patlak sayi noktada'
    """
    return re.sub(r"\d+", "sayi", metin)


def tekrar_normalize(metin: str) -> str:
    """Aynı harfin 3+ kez tekrarlanmasını 2'ye indirir.

    Neden? İnsanlar vurgu için 'çooook', 'yoooo', 'lütfeeeen' yazar.
    Bu kelimelerin standart formuyla eşleşmesi için normalleştirme gerekir.
    Örnek: 'çooook kötü' → 'çook kötü'  (TF-IDF 'çok' ile eşleştiremez ama
    daha temiz bir token elde edilir)
    """
    return re.sub(r"(.)\1{2,}", r"\1\1", metin)


# ─── Ana Metin Temizleme Fonksiyonu ──────────────────────────────────────────

def metin_temizle(metin: str) -> str:
    """Ham şikayet metnini 11 adımda temizler ve normalleştirir.

    Adımlar (sırasıyla):
      0.  HTML etiket ve özel karakter temizleme (<br>, &nbsp; vb.)
      1.  Türkçe küçük harf dönüşümü  (İ→i, I→ı hatasız)
      2.  URL ve e-posta adresi kaldırma
      3.  Emoji / Unicode sembol kaldırma  (U+024F üstü)
      4.  Sosyal medya pattern temizleme  (@mention, #hashtag)
      5.  Noktalama tekrarı normalleştirme  (!!!! → !)
      6.  Sayı normalleştirme  (rakam → sayi)  ← noktalama kaldırmadan ÖNCE!
      7.  Noktalama ve özel karakter kaldırma  (Türkçe harfler + 'sayi' korunur)
      8.  Uzayan karakter normalleştirme  (çooook → çook)
      9.  Çoklu boşluk → tek boşluk
      10. Stopword kaldırma + kısa token filtresi  (1 karakter düşürülür)
    """
    if not isinstance(metin, str):
        return ""

    # ADIM 0 — HTML etiketlerini temizle (web form kaynaklı artıklar)
    metin = html_temizle(metin)

    # ADIM 1 — Türkçe-uyumlu küçük harf
    metin = tr_lowercase(metin)

    # ADIM 2 — URL ve e-posta kaldır
    metin = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", metin)

    # ADIM 3 — Emoji ve Unicode sembolleri kaldır (U+024F üstü)
    metin = emoji_kaldir(metin)

    # ADIM 4 — Sosyal medya patternleri kaldır (@mention, #hashtag)
    metin = sosyal_medya_temizle(metin)

    # ADIM 5 — Noktalama tekrarını normalleştir (!!!! → !, ??? → ?)
    metin = noktalama_normalize(metin)

    # ADIM 6 — Sayısal ifadeleri normalize et (noktalama kaldırmadan ÖNCE çalışmalı;
    #           yoksa rakamlar ADIM 7'de zaten silindiğinden 'sayi' tokeni oluşmaz)
    metin = sayi_normalize(metin)

    # ADIM 7 — Noktalama ve özel karakter kaldır (Türkçe harfler + 'sayi' tokeni korunur)
    metin = re.sub(r"[^a-züğışöç\s]", " ", metin)

    # ADIM 8 — Uzayan karakterleri kıs (çooook → çook)
    metin = tekrar_normalize(metin)

    # ADIM 9 — Tekrarlanan boşlukları tek boşluğa indir
    metin = re.sub(r"\s+", " ", metin).strip()

    # ADIM 10 — Stopword kaldır ve kısa token filtrele
    kelimeler = metin.split()
    kelimeler = [k for k in kelimeler if k not in TR_STOPWORDS and len(k) >= 2]

    return " ".join(kelimeler)


# ─── Veri Hazırlama ───────────────────────────────────────────────────────────

def veri_hazirla(df: pd.DataFrame) -> pd.DataFrame:
    """Ham DataFrame'e temizlenmiş metin sütunu ekler."""
    df = df.copy()
    df["temiz_metin"] = df["sikayet_metni"].apply(metin_temizle)
    # Boş metin olan satırları düşür
    df = df[df["temiz_metin"].str.len() > 5].reset_index(drop=True)
    return df


# ─── Vektörizasyon ────────────────────────────────────────────────────────────

def vectorizer_olustur() -> TfidfVectorizer:
    """
    Kelime n-gramları (1,2) + karakter n-gramları (2,4) kombine TF-IDF.
    Türkçe morfolojik varyantları yakalamak için karakter n-gramları kritiktir.
    """
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=5,          # çok nadir şablon-özgü tokenları at (eskiden 2)
        max_df=0.88,       # çok yaygın (anlamsız) tokenları at (eskiden 0.95)
        sublinear_tf=True, # log(1 + tf) ile ölçekleme
        max_features=7_000, # genellemeyi zorla (eskiden 30_000)
    )


def karakter_vectorizer_olustur() -> TfidfVectorizer:
    """Karakter n-gram TF-IDF — Türkçe ekler için."""
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=6,           # nadir şablon kalıplarını at (eskiden 3)
        max_df=0.88,        # çok yaygın karakter dizilerini at (eskiden 0.95)
        sublinear_tf=True,
        max_features=10_000, # toplam özellik 17K (eskiden 50K)
    )


# ─── Veri Bölme + Encoding ────────────────────────────────────────────────────

def veri_bol(df: pd.DataFrame):
    """
    DataFrame'i train / validation / test kümelerine böler.
    Stratified split ile tüm kümelerde sınıf dengesi korunur.
    """
    X = df["temiz_metin"].values
    y_kat = df["kategori"].values
    y_onc = df["oncelik"].values

    X_train_val, X_test, y_kat_tv, y_kat_test, y_onc_tv, y_onc_test = \
        train_test_split(X, y_kat, y_onc, test_size=TEST_SIZE,
                         random_state=RANDOM_SEED, stratify=y_kat)

    val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_kat_train, y_kat_val, y_onc_train, y_onc_val = \
        train_test_split(X_train_val, y_kat_tv, y_onc_tv,
                         test_size=val_ratio,
                         random_state=RANDOM_SEED, stratify=y_kat_tv)

    return (X_train, X_val, X_test,
            y_kat_train, y_kat_val, y_kat_test,
            y_onc_train, y_onc_val, y_onc_test)


# ─── Tam Pipeline ─────────────────────────────────────────────────────────────

class MetinOnIsleyici:
    """Fit/transform interface'i ile tam ön işleme pipeline'ı."""

    def __init__(self):
        self.vectorizer     = vectorizer_olustur()
        self.char_vectorizer = karakter_vectorizer_olustur()
        self.label_encoder  = LabelEncoder()
        self._fitted = False

    def fit_transform(self, X_train, y_train):
        X_word  = self.vectorizer.fit_transform(X_train)
        X_char  = self.char_vectorizer.fit_transform(X_train)
        from scipy.sparse import hstack
        X_combined = hstack([X_word, X_char])
        y_encoded  = self.label_encoder.fit_transform(y_train)
        self._fitted = True
        return X_combined, y_encoded

    def transform(self, X):
        if not self._fitted:
            raise RuntimeError("Önce fit_transform çağırılmalıdır.")
        from scipy.sparse import hstack
        X_word = self.vectorizer.transform(X)
        X_char = self.char_vectorizer.transform(X)
        return hstack([X_word, X_char])

    def encode_labels(self, y):
        return self.label_encoder.transform(y)

    def decode_labels(self, y_encoded):
        return self.label_encoder.inverse_transform(y_encoded)

    def kaydet(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self.vectorizer,     VECTORIZER_PATH)
        joblib.dump(self.label_encoder,  LABEL_ENCODER_PATH)
        joblib.dump(self.char_vectorizer,
                    os.path.join(MODEL_DIR, "char_vectorizer.joblib"))
        feature_names = (list(self.vectorizer.get_feature_names_out()) +
                         list(self.char_vectorizer.get_feature_names_out()))
        joblib.dump(feature_names, FEATURE_NAMES_PATH)
        print(f"[OK] Vectorizer ve LabelEncoder kaydedildi -> {MODEL_DIR}")

    @classmethod
    def yukle(cls):
        obj = cls.__new__(cls)
        obj.vectorizer      = joblib.load(VECTORIZER_PATH)
        obj.label_encoder   = joblib.load(LABEL_ENCODER_PATH)
        obj.char_vectorizer = joblib.load(
            os.path.join(MODEL_DIR, "char_vectorizer.joblib"))
        obj._fitted = True
        return obj


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from config import RAW_DATA_PATH
    df = pd.read_csv(RAW_DATA_PATH)
    df = veri_hazirla(df)
    os.makedirs(os.path.dirname(PROCESSED_DATA), exist_ok=True)
    df.to_csv(PROCESSED_DATA, index=False, encoding="utf-8-sig")
    print(f"[OK] İşlenmiş veri kaydedildi -> {PROCESSED_DATA}")
    print(f"     Toplam kayıt: {len(df)}")
