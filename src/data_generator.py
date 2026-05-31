"""
BelediyeAI - Gerçekçi Sentetik Şikayet Verisi Üreticisi v2
──────────────────────────────────────────────────────────
Halk ağzı, yazım hataları, duygusal ton, devrik cümle, SMS dili,
eksik/yanlış noktalama ve 7 farklı yazım stili ile ~%98 gerçekçilik.

Her şikayet metni: şablon seç → yer doldur → stil uygula → gürültü ekle
"""

import re
import random
import uuid
import unicodedata
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from tqdm import tqdm

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (KATEGORILER, ILCELER, DURUMLAR, DURUM_AGIRLIKLARI,
                    COZUM_SURESI, RANDOM_SEED, DATA_SIZE,
                    KRITIK_KELIMELER, YUKSEK_KELIMELER, ONCELIK_SEVIYELERI)

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 1 — DOLDURMA KELİMELERİ (genişletilmiş)
# ══════════════════════════════════════════════════════════════════════════════

SOKAK_ISIMLERI = [
    # Klasik/tarihi isimler
    "Atatürk", "Cumhuriyet", "İstiklal", "Gazi", "Milli Egemenlik",
    "İnönü", "Fevzi Çakmak", "Kurtuluş", "Mimar Kemal", "Çiçek",
    # Doğa/bitki isimleri
    "Lale", "Gül", "Karanfil", "Menekşe", "Papatya", "Bahçe",
    "Bağlar", "Çınar", "Dut", "Elma", "Yıldız", "Güneş",
    "Orman", "Dağ", "Kırçiçeği", "Hanımeli", "Limon", "Defne",
    "Nar", "Kiraz", "Zeytin", "Çam", "Meşe", "Kavak",
    # Değer/kavram isimleri
    "Altay", "Hürriyet", "Barış", "Güven", "Sağlık", "Doğa",
    "Vatan", "Millet", "Özgürlük", "Demokrasi", "Bilim",
    # Coğrafi isimler
    "Karadeniz", "Ege", "Akdeniz", "Marmara", "Fırat", "Dicle",
    "Kızılırmak", "Sakarya", "Kocatepe", "Dumlupınar",
    # Ek isimler
    "Turan", "Alparslan", "Malazgirt", "Orhun", "Ergenekon",
    "Yeşilırmak", "Pınar", "Kaynak", "Şelale", "Bahar",
    "Çiğdem", "Nergis", "Zambak", "Sümbül", "Mimoza",
    "Şehit", "Kahraman", "Cesaret", "Onur", "Sevgi",
]

SURE_IFADELERI = [
    # Resmi/standart — gün/hafta/ay
    "3 gündür", "5 gündür", "7 gündür", "10 gündür",
    "1 haftadır", "2 haftadır", "3 haftadır", "4 haftadır",
    "1 aydır", "2 aydır", "3 aydır", "4 aydır", "6 aydır", "8 aydır",
    # Halk dili / belirsiz
    "uzun süredir", "aylardır", "baya zaman oldu", "epey oldu",
    "ne zamandır", "çok oldu", "bi kaç aydır", "sanırım 3-4 hafta",
    "geçen aydan beri", "bu yılın başından beri", "geçen kıştan beri",
    "geçen yazdan beri", "bayramdan beri", "seçimden beri",
    # Duygusal/vurgulu
    "defalarca şikayet etmemize rağmen hâlâ", "kaç aydır artık",
    "bitmek bilmiyor", "bir türlü çözülmüyor", "yıllardır",
    "tekrar tekrar bildirmemize rağmen", "onlarca kez söylememize rağmen",
    "şikayetten bezdik ama hâlâ",
    # Mevsimsel referans
    "kış başından beri", "yaz başından beri", "ilkbahardan beri",
    "sonbahardanberi",
    # SMS/kısa
    "3 hftdr", "bi hftdr", "aylardır ya", "haftalardr",
    # Bağlamsal
    "bildirim yaptığımızdan beri", "ilk şikayetimizden beri",
    "mahalle muhtarına söylediğimizden beri",
]

HAT_NUMARALARI = [
    "45", "112", "170", "173", "175", "190", "210",
    "230", "417", "480", "500", "600", "700", "58", "95",
]

ISYERI_TURLERI = [
    "kafe", "restoran", "market", "eğlence mekanı", "bar",
    "inşaat firması", "tamirci atölyesi", "müzik stüdyosu",
    "düğün salonu", "pavyon", "ahır", "fırın",
    "nargile kafe", "birahaus", "gece kulübü", "müzik kulübü",
    "çay bahçesi", "kafeterya", "fast food", "dönerci",
    "oto tamiri", "kaynakçı", "mermer kesim atölyesi",
    "beton santrali", "taşeron şirketi",
]

MAHALLELER = {
    "Çankaya":     ["Kavaklıdere", "Ayrancı", "Oran", "Çukurambar",
                    "Bahçelievler", "Emek", "Yıldız", "Dikmen", "Balgat"],
    "Keçiören":    ["Etlik", "Bağlum", "Kalaba", "Pınarbaşı",
                    "Ovacık", "Subayevleri", "Kanuni", "Savcılık"],
    "Mamak":       ["Hüseyingazi", "Kutludüğün", "Şahintepe",
                    "Karatepe", "Cevizlidere", "Dutluk"],
    "Yenimahalle": ["Batıkent", "Demetevler", "Şentepe", "Karşıyaka",
                    "Yunus Emre", "Ostim", "İvedik"],
    "Altındağ":    ["Atıfbey", "Hacıbayram", "Ulus", "Çinçin",
                    "Karapürçek", "Doğanbey"],
    "Sincan":      ["Fatih", "Atatürk", "Gündoğdu", "Plevne", "Yukarı"],
    "Etimesgut":   ["Elvankent", "Bağlıca", "Göksu", "Nallıhan"],
    "Pursaklar":   ["İstasyon", "Altınova", "Saray"],
    "Gölbaşı":     ["Tulumtaş", "Incek", "Mogan"],
    "Polatlı":     ["Cumhuriyet", "Fatih", "İstasyon"],
    "Beypazarı":   ["Merkez"], "Nallıhan": ["Merkez"],
    "Güdül":       ["Merkez"], "Haymana":  ["Merkez", "Bağlıca"],
    "Kalecik":     ["Merkez"], "Kızılcahamam": ["Merkez", "Çeltikçi"],
    "Bala":        ["Merkez"], "Çamlıdere": ["Merkez"],
    "Şereflikoçhisar": ["Merkez"], "Akyurt": ["Merkez", "Kuruçay"],
}

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 2 — STİL SİSTEMİ
# ══════════════════════════════════════════════════════════════════════════════

# 7 yazım stili ve seçilme ağırlıkları
STILLER     = ["resmi", "yari_resmi", "samimi", "sinirli", "umitsiz", "kisa", "sms"]
STIL_AGIR   = [0.12,    0.22,         0.28,     0.18,      0.10,      0.08,   0.02]

STIL_GIRISLER = {
    "resmi": [
        "Sayın yetkili, ",
        "İlgili makama, ",
        "Belediye şikayet hattına bildirmek istiyorum: ",
        "",
    ],
    "yari_resmi": [
        "Merhaba, ",
        "İyi günler, ",
        "Bilgi vermek istiyorum, ",
        "",
    ],
    "samimi": [
        "Merhaba ya, ",
        "Selam, ",
        "İyi günler, şunu sormak istiyordum: ",
        "Vallahi arkadaş, ",
        "Yav be, ",
        "",
    ],
    "sinirli": [
        "ARTIK YETER! ",
        "Bu nasıl bir hizmet?! ",
        "Kaç kez şikayet ettim, kaç kez!? ",
        "Bıktık artık! ",
        "Yok artık yani! ",
        "Sabır taşı çatlıyor! ",
    ],
    "umitsiz": [
        "Lütfen artık, ",
        "Allah rızası için, ",
        "Yardım edin lütfen, ",
        "Çok zor durumdayız, ",
        "Elimizden bir şey gelmiyor, ",
    ],
    "kisa": ["", "Kısaca: ", "Özetle: "],
    "sms":  ["", "slm ", "mrb ", "ya "],
}

STIL_KAPANISLAR = {
    "resmi": [
        " Gereğinin yapılmasını saygılarımla arz ederim.",
        " Acilen çözüme kavuşturulmasını talep ediyorum.",
        " İlgili birimin en kısa sürede harekete geçmesini bekliyorum.",
        " Bilgilerinize arz ederim.",
    ],
    "yari_resmi": [
        " Yardımcı olursanız sevinirim, teşekkürler.",
        " En kısa sürede çözüm bekliyorum.",
        " Umarım ilgilenilir, iyi çalışmalar.",
        " Teşekkürler.",
    ],
    "samimi": [
        " Çözerseniz iyi olur ya, teşekkürler.",
        " Yardımcı olursanız sevinirim.",
        " Hayırlı işler.",
        " Çok makbule geçer.",
        " İyi çalışmalar.",
    ],
    "sinirli": [
        " Artık bekliyorum, hemen çözülsün!",
        " SABIR KALMADI! Bir şeyler yapın!",
        " Bu kabul edilemez, çözüm istiyorum derhal!",
        " Ne zaman düzelecek bu?!",
        " Artık savcılığa şikayet edeceğim.",
    ],
    "umitsiz": [
        " Lütfen bir şey yapın artık...",
        " Yorulduk gerçekten...",
        " Ne zaman biter bu çile...",
        " Çaresiziz, lütfen...",
    ],
    "kisa": [
        " Bakılsın.",
        " Çözüm bekliyorum.",
        " Ne zaman?",
        "",
        " Acil.",
    ],
    "sms": [
        " lütfn bakın",
        " bi baksanız ya",
        " ne zaman düzlcek",
        " acl",
        " plz",
        "",
    ],
}

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 3 — DÖNÜŞÜM (TRANSFORMATION) FONKSİYONLARI
# ══════════════════════════════════════════════════════════════════════════════

TR_OZEL_MAP = {
    "ğ": "g", "Ğ": "G",
    "ü": "u", "Ü": "U",
    "ş": "s", "Ş": "S",
    "ı": "i",
    "ç": "c", "Ç": "C",
    "ö": "o", "Ö": "O",
}

SAMIMI_DOLGULAR = [
    ("toplanmıyor", "toplanmıyor artık"),
    ("gelmiyor", "gelmiyor bir türlü"),
    ("bozuk", "bozuk ya"),
    ("sorunu", "sorunu falan"),
    ("çözüm", "bi çözüm"),
    ("bakılmasını", "bakılmasını artık"),
]

DOLGU_KELIMELER = ["yani", "işte", "ya", "falan", "filen", "vesaire", "artık"]

def _typo_ekle(metin: str, oran: float = 0.30) -> str:
    """
    Gerçekçi Türkçe yazım hataları ekler.
    Mobil klavye: Türkçe özel karakter düşürme (en yaygın hata türü).
    """
    if random.random() > oran:
        return metin

    secenekler = [
        # 1. Türkçe özel karakter düşürme (en yaygın, özellikle mobil)
        lambda m: _ozel_harf_duşur(m),
        # 2. Tek harf düşürme (hızlı yazım hatası)
        lambda m: _harf_duşur(m),
        # 3. Harf tekrarlama ("sokakk", "çöpler" → "çöppler")
        lambda m: _harf_tekrarla(m),
        # 4. İki harfi yer değiştirme ("toplanmıyor" → "topalnmıyor")
        lambda m: _harf_yer_degistir(m),
        # 5. Boşluk kaybı (iki kelime birleşir)
        lambda m: _bosluk_kaldir(m),
    ]

    n = random.choices([1, 2], weights=[0.75, 0.25])[0]
    for _ in range(n):
        fn = random.choice(secenekler)
        metin = fn(metin)
    return metin

def _ozel_harf_duşur(metin: str) -> str:
    """Türkçe özel harflerden birini ASCII muadiliyle değiştirir."""
    for tr, en in TR_OZEL_MAP.items():
        if tr in metin:
            # Sadece ilk bulduğunu değiştir (gerçekçi — tek hata)
            return metin.replace(tr, en, 1)
    return metin

def _harf_duşur(metin: str) -> str:
    """Rastgele bir harfi kaldırır."""
    if len(metin) < 8:
        return metin
    idx = random.randint(2, len(metin) - 3)
    return metin[:idx] + metin[idx + 1:]

def _harf_tekrarla(metin: str) -> str:
    """Rastgele bir harfi tekrarlar."""
    if len(metin) < 5:
        return metin
    idx = random.randint(1, len(metin) - 2)
    return metin[:idx] + metin[idx] + metin[idx:]

def _harf_yer_degistir(metin: str) -> str:
    """Komşu iki harfi yer değiştirir."""
    if len(metin) < 6:
        return metin
    idx = random.randint(1, len(metin) - 3)
    lst = list(metin)
    lst[idx], lst[idx + 1] = lst[idx + 1], lst[idx]
    return "".join(lst)

def _bosluk_kaldir(metin: str) -> str:
    """İki kelime arasındaki boşluğu kaldırır."""
    bosluklar = [i for i, c in enumerate(metin) if c == " "]
    if not bosluklar:
        return metin
    idx = random.choice(bosluklar)
    return metin[:idx] + metin[idx + 1:]

def _noktalama_degistir(metin: str) -> str:
    """
    Noktalama çeşitliliği sağlar.
    Gerçek insanlar: nokta koymaz, çok ünlem koyar, üç nokta kullanır.
    """
    secim = random.random()
    if secim < 0.20:
        # Tüm noktaları kaldır
        metin = metin.replace(".", "").replace(",", "")
    elif secim < 0.35:
        # Son nokta yerine ünlem
        metin = metin.rstrip(". ") + "!"
    elif secim < 0.45:
        # Çift ünlem
        metin = metin.rstrip(". ") + "!!"
    elif secim < 0.55:
        # Üç nokta ile bitir
        metin = metin.rstrip(". ") + "..."
    elif secim < 0.65:
        # Noktalama yok, sadece boşlukla bırak
        metin = metin.rstrip(".,!? ")
    # Kalan %35: orijinal bırak
    return metin

_TR_LOWER_MAP = str.maketrans(
    "ABCDEFGHIİJKLMNOÖPRSŞTUÜVYZ",
    "abcdefghıijklmnoöprsştuüvyz"
)

def _tr_lower(metin: str) -> str:
    """Türkçe-uyumlu küçük harf (İ→i, I→ı hatasız)."""
    return unicodedata.normalize("NFC", metin.translate(_TR_LOWER_MAP))

def _nfc(metin: str) -> str:
    """Unicode NFC normaliz — combining karakter sorunlarını önler."""
    return unicodedata.normalize("NFC", metin)

def _buyuk_harf_karistir(metin: str, oran: float = 0.35) -> str:
    """
    Sinirli yazım: bazı kelimeler TAMAMEN büyük.
    Bazı cümleler tamamen küçük (büyük harf unutulmuş).
    """
    secim = random.random()
    if secim < 0.40:
        # Rastgele 1-2 kelimeyi büyük yap
        kelimeler = metin.split()
        for i in random.sample(range(len(kelimeler)),
                               min(2, len(kelimeler))):
            if len(kelimeler[i]) > 3:
                kelimeler[i] = kelimeler[i].upper()
        return _nfc(" ".join(kelimeler))
    elif secim < 0.55:
        return _nfc(metin.upper())
    else:
        return _tr_lower(metin)

def _samimi_kelime_ekle(metin: str) -> str:
    """Metne samimi dolgu kelimesi enjekte eder."""
    for eski, yeni in SAMIMI_DOLGULAR:
        if eski in metin and random.random() < 0.4:
            return metin.replace(eski, yeni, 1)
    # Rastgele yere dolgu ekle
    if random.random() < 0.3:
        dolgu = random.choice(DOLGU_KELIMELER)
        kelimeler = metin.split()
        if len(kelimeler) > 3:
            pos = random.randint(1, len(kelimeler) - 1)
            kelimeler.insert(pos, dolgu)
            metin = " ".join(kelimeler)
    return metin

def _sms_kisalt(metin: str) -> str:
    """SMS diline dönüştürür: kısaltmalar, harf düşürme."""
    kisaltmalar = {
        # Fiil kısaltmaları
        "toplanmıyor": "topanmıo",
        "çalışmıyor": "calışmıo",
        "gidiyor": "giyo",
        "gelmiyorlar": "gelmyolar",
        "bakılmasını": "bakılmasn",
        "bakılmıyor": "bakılmıyo",
        "düzeltilmedi": "düzltlmedi",
        "düzeltilmiyor": "düzltlmiyo",
        # Talep ifadeleri
        "talep ediyorum": "talep edym",
        "şikayet ediyorum": "şikayet edym",
        "bildiriyorum": "bildirym",
        # Sözcük kısaltmaları
        "lütfen": "lütfn",
        "bildirim": "bldrim",
        "sokağında": "sokağnda",
        "mahallesinde": "mahallesnd",
        "caddesinde": "caddesnd",
        "bulunmaktadır": "var",
        "yaşanmaktadır": "yaşanıyor",
        "görülmektedir": "görülüyor",
        "gerekmektedir": "gerekiyor",
        "yapılmamaktadır": "yapılmıyor",
        # Yaygın kelime kısaltmaları
        "bir": "br",
        "için": "icin",
        "çok": "cok",
        "daha": "dha",
        "ama": "am",
        "tamam": "tmm",
        # Çevrimiçi dil
        "teşekkürler": "tşk",
        "iyi çalışmalar": "iyi calsmalar",
    }
    for uzun, kisa in kisaltmalar.items():
        if uzun in metin.lower():
            metin = re.sub(uzun, kisa, metin, flags=re.IGNORECASE, count=1)
    return metin

def _devrik_yap(cumle: str) -> str:
    """
    Basit devrik cümle: fiili başa veya ortaya alır.
    Türkçe'de 'toplanmıyor çöpler' gibi devrik kullanım yaygın.
    """
    kelimeler = cumle.split()
    if len(kelimeler) < 4:
        return cumle
    # Son kelimeyi (genellikle fiil) başa al
    if random.random() < 0.3:
        return kelimeler[-1] + " " + " ".join(kelimeler[:-1])
    return cumle

def stil_uygula(metin: str, stil: str) -> str:
    """Şablon metnine seçilen stili uygular."""
    giris   = random.choice(STIL_GIRISLER[stil])
    kapanis = random.choice(STIL_KAPANISLAR[stil])

    if stil == "sinirli":
        metin = _buyuk_harf_karistir(metin, oran=0.5)
        metin = _noktalama_degistir(metin)

    elif stil == "samimi":
        metin = _samimi_kelime_ekle(metin)
        if random.random() < 0.3:
            metin = _devrik_yap(metin)

    elif stil == "sms":
        metin = _sms_kisalt(metin)
        metin = _typo_ekle(metin, oran=0.7)
        metin = _tr_lower(metin)
        kapanis = _tr_lower(kapanis)

    elif stil == "kisa":
        # Sadece ilk cümleyi al
        cumleler = re.split(r"[.!?]", metin)
        metin = cumleler[0].strip() if cumleler else metin

    elif stil == "umitsiz":
        if random.random() < 0.4:
            metin = metin.rstrip(". ") + "..."

    # Genel gürültü (tüm stiller için, farklı oranlarda)
    noise_oran = {"resmi": 0.05, "yari_resmi": 0.10, "samimi": 0.20,
                  "sinirli": 0.15, "umitsiz": 0.15, "kisa": 0.10, "sms": 0.60}
    metin = _typo_ekle(metin, oran=noise_oran.get(stil, 0.15))

    # Noktalama varyasyonu (resmi hariç)
    if stil not in ("resmi",) and random.random() < 0.3:
        metin = _noktalama_degistir(metin)

    return (giris + metin + kapanis).strip()


# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 4 — GENİŞLETİLMİŞ ŞABLONLAR
# Her alt kategori için 10-14 şablon, farklı ses ve tonlarda
# ══════════════════════════════════════════════════════════════════════════════

SABLONLAR = {

    # ── ALT YAPI ────────────────────────────────────────────────────────────
    "Altyapı": {
        "Yol Bozukluğu": [
            "{mahalle} mahallesinde {sokak} sokağında yol {sure} bozuk durumda, araç lastikleri zarar görüyor.",
            "{ilce} bölgesinde {sokak} caddesinde derin çukurlar var, {sure} kimse gelmiyor.",
            "Evimizin önündeki {sokak} sokağı {sure} bu halde, araba geçemiyor neredeyse.",
            "{sokak} yolu paramparça olmuş, {sure} böyle. Kaza beklemiyoruz mu?",
            "Bizim {sokak}'ta yol delik deşik, {sure} düzeltilmedi. Bir bakan yok mu?",
            "{mahalle}'de {sokak} caddesindeki çukurlar araçlara zarar veriyor, {sure} bu böyle gidiyor.",
            "{sokak} sokağında zemin çökmüş, {sure} üstüne bir şey yapılmıyor. Tehlikeli.",
            "Gece {sokak}'tan geçmeye çalışırken çukura girdik, {sure} bu durum böyle, artık yeter.",
            "{ilce} {mahalle} {sokak} yolu tam bir felaket, asfaltta dev çukurlar var, {sure} şikayet etmemize rağmen ses yok.",
            "{sokak} caddesi {sure} bozuk. Lastik patlatmaktan bıktık, gelin bir bakın.",
            "Yolumuz çok kötü durumda. {mahalle} {sokak} {sure} böyle, ağır araçlar geçince daha da kötüleşiyor.",
            "Komşularla konuştuk, hepsi şikayetçi. {sokak} yolu {sure} bozuk, ne zaman onarılacak?",
            # Kategoriler arası karışıklık yaratacak şablonlar (Ulaşım ile örtüşüyor)
            "Sokağımızdaki yol hem araç trafiğini hem de yaya geçişini engelliyor, {sure} böyle.",
            "Yol ve geçiş sorunu birlikte, {sokak}'ta {sure} ulaşım tam bir çile.",
            # Yeni: Soru kalıbı
            "{sokak}'taki çukurlar ne zaman kapatılacak? {sure} tek yanıt bile gelmedi.",
            "{mahalle} {sokak} yolu {sure} berbat, onarım için kim yetkili?",
            # Yeni: Aile/yaşlı etkisi
            "Yaşlı annem {sokak}'tan geçerken çukura basıp düşme riski var, {sure} tehlike devam ediyor.",
            "Çocuklarım okula giderken {sokak}'taki çukurlardan geçmek zorunda kalıyor, {sure} böyle.",
            # Yeni: Mevsim/aciliyet
            "Kış geliyor, {sokak} düzeltilmezse buzlu zeminde kaza kaçınılmaz. Acil onarım şart.",
            "Yağmurla birlikte {sokak}'taki çukurlar göle dönüyor, araçlar hasar görüyor.",
            # Yeni: Numaralı liste kalıbı
            "1) {sokak} yolu harap 2) {sure} şikayet ettik 3) Sonuç sıfır. Bu nasıl bir hizmet?",
            # Yeni: Karşılaştırma
            "{mahalle}'de sadece {sokak}'ta sorun var, diğer sokaklar iyi. Biz neden mağduruz?",
            # Yeni: Mali etki
            "Lastik {sayi} kez patladı {sokak} çukurlarından. Bu hasarın tazminatını kim ödeyecek?",
            # Yeni: Sosyal medya tarzı (hashtag ile)
            "{sokak} yolu berbat! {sure} düzeltilmedi, artık dayanamıyoruz! #yolsorunu",
        ],
        "Kaldırım Sorunu": [
            "{sokak}'taki kaldırım taşları yerinden çıkmış, yaşlılar düşüyor neredeyse.",
            "{mahalle} {sokak} kaldırımı harap, yağmurda su birikip bataklik oluyor.",
            "Kaldırım levhaları kırılmış, keskin kenarlar çıkmış, çocuklar oynarken tehlikeli. {sokak} bölgesinde bu durum {sure} böyle.",
            "{sokak}'ta kaldırım yok mu yani? Böyle bir şey, arabanın üstünde yürümek zorundayız.",
            "{mahalle}'de {sokak} caddesinin kaldırımı {sure} bozuk, engellilerin geçmesi imkansız.",
            "Kaldırıma basınca taşlar oynuyor, {sokak}'ta {sure} böyle. Düşüp bir iş olursa kim sorumluluk alacak?",
            "{ilce} {sokak} kaldırım durumu berbat. Taşlar çıkmış, çamur toprak. {sure} böyle, bir bakılsın artık.",
            "Bebek arabasıyla {sokak}'taki kaldırımdan geçemiyoruz, çok bozuk.",
            # Yeni şablonlar
            "Engelli vatandaşlar için erişilebilir kaldırım şart, {sokak}'ta rampa bile yok.",
            "Kaldırım taşları öyle bozulmuş ki {sokak}'ta yürümek tehlikeli, ayak bileği incinebilir.",
            "Yağmurda {sokak} kaldırımı göle döner, su birikintileri var, {sure} böyle.",
            "Kış gelmeden {sokak} kaldırımı onarılmazsa düşme kazaları başlar.",
            "{sokak}'taki kaldırım hasarı hem yayaları hem engellileri mağdur ediyor, {sure} böyle.",
            "Komşularımdan {sayi} kişi kaldırım taşına takılıp düştü. {sokak}'ta acil onarım şart.",
        ],
        "Rögar Kapağı": [
            "{sokak}'taki rögar kapağı kırılmış, gece göremezsin düşersin içine.",
            "Evimizin önündeki rögar kapağı çökmüş, arabalar geçince ses çıkarıyor, {sure} böyle.",
            "{mahalle} {sokak}'ta birden fazla rögar kapağı eksik, büyük tehlike var.",
            "Rögar kapağı yok ya, {sokak}'ta. Düşüp bir kaza olursa ne yapacaklar?",
            "{sokak} üzerinde rögar deliği açık duruyor, {sure} kimse kapatmıyor.",
            "Çocuğum bisikletle giderken rögar kapağına takıldı düştü. {sokak}'ta {sure} bozuk bu kapak.",
            "{ilce} {mahalle} tarafında {sokak}'ta açık rögar var, acil kapatılsın.",
            # Yeni şablonlar
            "Gece {sokak}'ta açık rögar fark edilmeden geçildi, az kalsın kaza oluyordu.",
            "Rögar kapağı araba geçişinde şiddetle fırlıyor, {sokak}'ta {sure} ciddi tehlike.",
            "{sokak}'ta rögar kapağı eksik, {sure} geçici bant bile konmadı. Acil!",
            "Bisiklet tekeri rögar deliğine düştü, çocuk yaralandı. {sokak}'ta acil bakım lazım.",
            "Açık rögar çocukların parktan geçtiği {sokak}'ta, hem tehlikeli hem ihmalkar.",
        ],
        "Asfalt Çökmesi": [
            "{sokak} caddesinde büyük asfalt çökmesi oldu, {sure} önlem yok.",
            "Zemin çökmüş {sokak}'ta, sanırım altında altyapı sorunu var, {sure} inceleme yok.",
            "{mahalle}'de {sokak} caddesi tam anlamıyla çökmüş. Bu nasıl bir yönetim ya.",
            "{sokak}'ta dev bir çukur oluştu, araçlar oradan geçemiyor. Yeterince bekledik artık.",
            "Asfalt çökmesi {ilce} {sokak}'ta, {sure} orada böyle duruyor. Trafik sorun yaşıyor.",
            # Kategoriler arası karışıklık yaratacak şablonlar (Su-Kanalizasyon ile örtüşüyor)
            "{sokak}'ta zemin çöktü, koku da var; boru patlamasından mı yoksa zemin sorundan mı belli değil.",
            "Yol çöküyor, belki altında su kaçağı var. {mahalle} {sokak}'ta {sure} böyle.",
            # Yeni şablonlar
            "{sokak}'taki çökme büyüyerek devam ediyor, fotoğraf çektim, {sure} hâlâ önlem yok.",
            "Asfalt çökmesi giderek genişliyor {sokak}'ta, altında boru patlamış olabilir.",
            "Akşam {sokak}'taki çökmeye araç tekeri düştü, neyse ki hafif hasarla kurtulduk.",
            "{mahalle} {sokak} çökmesinde su birikti, hem altyapı hem zemin sorunu bir arada.",
        ],
        "Köprü Hasarı": [
            "{mahalle} girişindeki köprüde çatlaklar var, yapısal güvenlik şüpheli.",
            "{sokak} üzerindeki köprünün korkulukları kırılmış, çocuklar için tehlikeli.",
            "Köprüde hasar gördüm, {mahalle} tarafındaki. Mühendis gönderilmeli.",
            "{sure} köprüdeki hasar görmezden geliniyor. Çöker bir gün bu köprü.",
            # Yeni şablonlar
            "Köprüde yük araçları geçiyor, yük sınırı işareti yok. {mahalle} için ciddi tehlike.",
            "{sokak} köprüsü {sure} kötüleşiyor, uzman gönderip kontrol edilmeli.",
            "Köprü korkuluğu kopmuş, çocuklar tehlikede. {mahalle} girişindeki köprü acil durumda.",
            "Su seviyesi yükselince köprü ayağı hasar gördü, sağlamlık muayenesi şart.",
        ],
    },

    # ── ULAŞIM ──────────────────────────────────────────────────────────────
    "Ulaşım": {
        "Otobüs Gecikmesi": [
            "{hat_no} hattı {sure} düzenli gecikiyor, her sabah 30-40 dakika bekliyoruz.",
            "{ilce}'ye giden {hat_no} otobüsü gelmiyor. {sure} böyle, çözüm nerede?",
            "Akşam {ilce}'den dönmek için {hat_no}'yi bekliyoruz, {sure} çok seyrek.",
            "{hat_no} hattına binmek için {sure} bekliyoruz. Yeter artık, araç sayısı artırılsın.",
            "Sabah işe gidiyorum, {hat_no} {sure} zamanında gelmiyor. İşe geç kalıyorum.",
            "{hat_no} {sure} yok ortada. Nerede bu otobüs?",
            "Bugün {hat_no}'yi 50 dakika bekledim. Yazık değil mi insanlara?",
            "Çocukları okula yetiştirmeye çalışıyoruz, {hat_no} {sure} gecikmeli. Çözüm istiiyoruz.",
            "{ilce} bölgesinde {hat_no} hattı yok sayılır gibi geliyor. {sure} aksaklık var.",
            "Yağmurda durakta bekliyoruz {hat_no} için, {sure} böyle gidiyor. Artık yeter.",
            "{hat_no} hattının seyahat süresi de uzadı, durak durak gidiyor, geç kalıyoruz.",
            # Yeni şablonlar
            "{hat_no}'yi uzun süre bekledim, sonra kalktı ama güzergahı değiştirmişti. {ilce} için bu kabul edilemez.",
            "Sabah 7'de {hat_no}'yi beklerken soğukta donuyorum, {sure} böyle. Öğrenciyim, sınava gidiyorum.",
            "{hat_no} hattında sefer sayısı yetersiz, saatte en az {sayi} kez gelsin.",
            "GPS uygulaması {hat_no}'nin geleceğini söylüyor ama gelmiyor. Sistem yanlış veri veriyor.",
            "{hat_no} düzensiz geliyor, planlamalı ulaşım mümkün değil {ilce}'den.",
            "Engelli vatandaşlar {hat_no}'ye durağa kaldırımsız binemiyor, iki kat mağdur.",
        ],
        "Durak Sorunu": [
            "{sokak} durağının çatısı yok, yağmurda ıslanıyoruz.",
            "{ilce} {sokak} durağında bank yok, yaşlılar ayakta bekliyor.",
            "{mahalle}'deki durak yanlış yerde, okul çıkışında çocuklar yola çıkıyor.",
            "{sokak} durağı harap, çatısı çökmüş. Kim sorumluluk alacak?",
            "Kış aylarında durakta bekliyoruz, çatı yok, üstelik sokak lambası da yok orada.",
            "{sokak}'ta durak yok zaten, en yakın durak çok uzakta. Yeni durak lazım.",
            "Durak levhası okunmuyor, hangi hat geçiyor anlaşılmıyor. {mahalle} {sokak} için.",
            # Yeni şablonlar
            "{sokak} durağına çatı yapılsa ne olur? Yağmurda ıslanıyoruz, {sure} böyle.",
            "Yeni mahalle kuruldu {mahalle}'ye ama güzergaha durak eklenmedi, {hat_no} uğramıyor.",
            "Durak aydınlatması yok {sokak}'ta, gece beklemek güvensiz hissettiriyor.",
            "Duraktaki bilgi panosu yırtılmış, hangi hat geçiyor, ne zaman geliyor bilinmiyor.",
            "Durak konumu değiştirildi ama tabela güncellenmedi. {mahalle} {sokak} karışıklık var.",
        ],
        "Trafik Lambası": [
            "{sokak} kavşağındaki trafik lambası {sure} çalışmıyor, kazalar oluyor.",
            "{ilce} {sokak} kavşağında lamba arızalı, tehlikeli.",
            "Sarı lamba sürekli yanıyor {sokak}'ta, kimse geçemiyor düzgün.",
            "{sure} {sokak} kavşağında lamba yok, sürücüler kendi haline.",
            "Kavşakta lamba bozuk, {mahalle} tarafı {sure} böyle. Kaza olmasını mı bekliyorlar?",
            "{sokak} ile {cadde} kesişiminde lamba {sure} çalışmıyor.",
            # Aydınlatma kategorisiyle örtüşen şablonlar
            "Lamba arızalı, sokak da karanlık. {sokak}'ta hem aydınlatma hem trafik sorunu var.",
            "Kavşak karanlık, sinyal de çalışmıyor, gece geçiş tamamen tehlikeli.",
            # Yeni şablonlar
            "{sokak} kavşağında lamba arızalı, yakın zamanda {sayi} araç çarpışma yaşadı.",
            "Kırmızı ışık sürekli yanıyor {sokak}'ta, araç geçemiyor, sürücüler lampaları atlamaya başladı.",
            "Lamba senkronizasyonu bozuk, {sokak} boyunca her kavşakta duruyoruz, gecikme oluyor.",
            "Yeşil ışık çok kısa sürüyor {sokak} kavşağında, yaşlılar ve yayalar geçemiyor.",
        ],
        "Park İhlali": [
            "{sokak}'ta araçlar kaldırıma çıkıyor, yaya geçemiyor.",
            "Engelli park yeri {ilce} {sokak}'ta sürekli işgal ediliyor, denetim yok.",
            "Esnafın aracı {sokak} kaldırımında, {sure} böyle, bir şey yok.",
            "{sokak} tamamen park yeri gibi olmuş, trafik geçemiyor.",
            "Kaldırıma çıkarak park eden araçlar yüzünden engelli komşum geçemiyor.",
            # Zabıta/İşgal kategorisiyle örtüşen şablonlar
            "Park ihlali ve kaldırım işgali birlikte, zabıta denetimi de yok ortada.",
            "Araç hem yola hem kaldırıma çıkmış, bu işgal ve park ihlali aynı anda.",
            # Yeni şablonlar
            "{sokak}'taki yasadışı park yüzünden ambulans geçemedi dün, çok ciddi bir durum.",
            "Okul önünde {sokak}'ta veli araçları her gün kaldırıma çıkıyor, trafik ekibi nerede?",
            "Engelli park yerine sağlıklı araç park ediyor, {sokak} {sure} böyle, tutanak kesilsin.",
            "AVM çıkışında {sokak}'a park eden araçlar yolu kapattı, trafik felç oldu.",
        ],
        "Yol İşaretleme": [
            "{sokak} yol çizgileri silinmiş, gece anlayamıyorsun nerede ayrılacağını.",
            "{ilce} {sokak}'ta şeritler belli değil, uyarı levhaları da yok.",
            "Hız sınırı levhası yok {sokak}'ta, herkes deli gibi gidiyor.",
            "{sokak}'taki ok işaretleri {sure} silinmiş, yenilensin artık.",
            # Yeni şablonlar
            "{sokak} bisiklet yolu çizgisi silinmiş, bisikletçiler tehlikede.",
            "Dur işareti levhası {sokak}'ta devrilmiş, kimse fark etmiyor. Acil düzeltilsin.",
            "Hız tümsekleri öncesi uyarı işareti yok {sokak}'ta, araçlar farketmeden geçiyor.",
            "{sokak} yol çizgileri {sure} silinmiş, şerit sayısı anlaşılmıyor, gece çok tehlikeli.",
        ],
    },

    # ── ÇEVRE ───────────────────────────────────────────────────────────────
    "Çevre": {
        "Gürültü Kirliliği": [
            "{sokak}'taki {isyeri_turu} gece geç saatlere kadar yüksek sesle müzik çalıyor, uyuyamıyoruz.",
            "{mahalle}'de inşaat {sure} gece de çalışıyor, dayanılır gibi değil.",
            "Komşu {sure} tadilat yapıyor, gürültüden evde oturamıyoruz. Ruhsatı var mı acaba?",
            "Gece 2'de {sokak}'taki {isyeri_turu} müzik çalıyor. Bu normal mi?",
            "{ilce}'de {sokak}'taki düğün salonu her hafta sonu gece 3'e kadar müzik çalıyor.",
            "{sure} aynı saat aynı gürültü. {sokak} {isyeri_turu} bir türlü saatlere uymuyorlar.",
            "Çocuk uyumuyor, {sokak}'taki gürültü yüzünden. Lütfen bir denetim yapılsın.",
            "İnşaat gürültüsü {sure} devam ediyor, gündüz olsa neyse ama gece de çalışıyorlar.",
            # Zabıta kategorisiyle örtüşen şablonlar
            "{sokak}'taki {isyeri_turu} ruhsatı var mı şüpheli, gece de ses yapıyor, denetim şart.",
            "Bu işletmenin çalışma saatlerine uyup uymadığı belli değil, {sure} gürültü devam ediyor.",
            # Yeni şablonlar
            "Gece 3'te {sokak} {isyeri_turu} müzikten evimde uyuyamıyorum. Çocuklar okul var sabah!",
            "İnşaat sabah 7'de başlıyor gece yarısına kadar sürüyor. {sokak}'ta {sure} böyle.",
            "Seyyar satıcı {sokak}'ta hoparlörle bağırıyor, {sure} bu gürültü dayanılmaz.",
            "Klima dış ünitesi {sure} gürültü yapıyor. Komşu {sokak}'ta bunu çözmeyi reddediyor.",
            "Tatil günleri {sokak}'taki partiler sabaha kadar sürdü, uyku uyunamadı.",
        ],
        "Hava Kirliliği": [
            "{sokak} yakınındaki fabrikadan {sure} duman geliyor, nefes almak zorlaşıyor.",
            "{ilce}'de araçların egzoz dumanı çok yoğun, bir şey yapılmalı.",
            "Sanayi bölgesinden gelen duman {mahalle}'ye kadar ulaşıyor, solunum sorunu yaşıyoruz.",
            "{sokak} tarafında yakma kokusu var, {sure} böyle. Kaynak tespit edilmeli.",
            # Yeni şablonlar
            "Mahalleye {sure} duman geliyor, solunum hastası çocuğum için tehlike. {mahalle} tarafı.",
            "{sokak}'ta araçlar uzun sure rölantide bekletiliyor, egzoz gazı içeri giriyor.",
            "Kıkırdak yakma kokusu {sokak}'ta {sure} var, kaynak tespit edilip durdurulsun.",
            "Kömür yakan komşular {mahalle}'de çoğaldı, hava giderek kötüleşiyor.",
        ],
        "Ağaç Kesimi": [
            "{sokak}'taki ağaçlar gerekçesiz kesiliyor, yeşil alan yok oldu.",
            "{mahalle}'de {sure} bir bir ağaçlar biçilip gidiyor. Neden?",
            "{sokak}'ta ruhsatsız ağaç kesimi var, yetkili bir baksın.",
            "Yaşlı çınar ağaçları {mahalle}'de kesildi, kimse sormadı. Imar çalışması mı?",
            # Yeni şablonlar
            "{sokak}'ta yeni inşaat için ağaçlar katledildi, çevre düzeni mahvoldu.",
            "{mahalle}'deki oturaklı çınar ağaçları biçildi, kimseye sorulmadı. Neden?",
            "Ağaç kesimi ruhsatsız yapılmış görünüyor, {sokak}'ta enkaz var hâlâ.",
            "Budama değil tam kesim yapıldı, {sokak} gölgesiz kaldı, yazın bunalacağız.",
        ],
        "Su Kirliliği": [
            "{mahalle} yakınındaki dereye atık boşaltılıyor, kötü koku ve renk değişimi var.",
            "{sokak} tarafında dereye bir şeyler döküyor biri, kimse müdahale etmiyor.",
            "Fabrika atığı suya karışıyor sanırım, {ilce} {mahalle} tarafında.",
            # Yeni şablonlar
            "{mahalle} deresi köpüklü akmaya başladı, atık mı karışıyor? Bakılsın.",
            "Su rengi değişmiş {sokak} tarafındaki kanalda, çevresel risk var.",
            "Balık ölümleri başladı {mahalle} deresinde. Acil inceleme gerekiyor.",
            "{sure} atık suyla kirlenmiş dere kokusu mahalleye yayılıyor, sağlık tehlikesi var.",
        ],
        "Kaçak Yapı": [
            "{sokak}'ta ruhsatsız inşaat başladı, imar birimi bilgili mi?",
            "{mahalle} {sokak}'a kaçak yapı çekiliyor, yıllardır şikayet ediyoruz.",
            "Komşu ruhsatsız depo inşa etti, hem yasadışı hem tehlikeli.",
            "{sokak}'ta izinsiz kat çıkılıyor, denetim lazım.",
            # İmar-Ruhsat kategorisiyle örtüşen şablonlar
            "{mahalle}'de imar planına aykırı yapı var, ruhsat durumu ve çevresel etki ikisi de sorun.",
            "Kaçak inşaat hem imar ihlali hem çevre sorunu, {sokak}'ta {sure} devam ediyor.",
            # Yeni şablonlar
            "{sokak}'ta gece yarısı beton döküldü, kaçak inşaatı gizlemeye çalışıyorlar.",
            "3 katlı ruhsatlı bina 6 kata çıktı. {mahalle} {sokak}'ta imar ihlali çok açık.",
            "Kaçak yapı tamam ama şantiye güvenliği de yok, çocuklar içine giriyor. {sokak}.",
            "Ruhsatsız yapı tamamlandı, belediye neden durdurmadı? {mahalle} {sokak} için.",
        ],
    },

    # ── TEMİZLİK ────────────────────────────────────────────────────────────
    "Temizlik": {
        "Çöp Toplanmıyor": [
            "{mahalle} {sokak}'ta çöpler {sure} toplanmıyor, koku ve sağlık sorunu başladı.",
            "Bizim {sokak}'ta {sure} çöpçü gelmiyor be. Çöpler başımızı yiyor.",
            "{ilce} {sokak} çöp sorunu {sure} devam ediyor. Bir söyleyin şu adamlara.",
            "Çöpler {sure} birikmiş, hayvanlar karıştırıyor etrafa saçıyor. {sokak} bir felaket.",
            "{sure} çöp toplanmıyor! Bu nasıl bir hizmet?! {mahalle} çöp yığınına döndü.",
            "Lütfen {mahalle} {sokak}'taki çöpleri toplayın, {sure} bekliyoruz.",
            "Yaz sıcağında çöp kokusu dayanılmaz. {sokak}'ta {sure} toplanmıyor.",
            "{sokak} sokağı çöp sorunu. {sure} bekliyoruz, bir şey yok.",
            "Çocuklar okula giderken çöp dağlarından geçiyor. {sokak}'ta {sure} toplanmıyor.",
            "Diğer sokaklar toplanıyor bizimki toplanmıyor. {sokak} {sure} böyle. Haksız.",
            "{sure} ÇÖPLER TOPLANMIYOR {sokak} sokaında. gelcek mi biri",
            "{sokak} sokaında çöler topanmıo {sure} bklıyoruz.",
            # Çevre kategorisiyle örtüşen şablonlar
            "Çöp birikince koku ve böcek sorunu da başladı, çevre kirliliği had safhaya ulaştı.",
            "Atıklar toplanmıyor, çevresel kirlilik oluşuyor, sağlık tehlikesi var artık.",
            # Yeni şablonlar
            "{sokak}'ta çöpler {sure} birikmiş, sıçan görüldü, hastalık riski var.",
            "Yaz sıcağında çöp kokusu dayanılmaz. {mahalle} {sokak} için haftalık toplama şart.",
            "Çöpçü arabası geçiyor ama {sokak}'a girmiyor, sanki görmüyor. {sure} böyle.",
            "Bayram tatili sonrası {sokak}'ta çöp dağları oluştu, acil temizleme ekibi lazım.",
            "Komşu sokaklar toplanıyor, {sokak} atlanıyor. Güzergah düzeltilsin lütfen.",
            "1) {sokak}'ta çöpler {sure} birikmiş 2) Koku dayanılmaz 3) Sağlık riski var. Acil!",
        ],
        "Konteyner Sorunu": [
            "{sokak}'taki konteyner kırılmış, kapısı kapanmıyor, çöpler etrafa saçılıyor.",
            "{mahalle} {sokak}'ta konteyner sayısı yetmiyor, nüfus arttı ama konteyner artmıyor.",
            "{sure} konteyner bozuk {sokak}'ta. Yeni takılsın ya.",
            "Konteyner leş gibi kokuyor, hiç yıkanmıyor. {sokak} {mahalle} için.",
            "Konteynerin kapısı açık kalmış, kediler fare girip çıkıyor.",
            # Yeni şablonlar
            "{sokak}'taki konteyner yetmiyor, nüfus artışıyla orantılı yeni konteyner lazım.",
            "Konteyner kapağı kırık, yağmurda su doluyor içine, kötü koku saçıyor.",
            "{sokak} konteynerleri {sure} yıkanmadı, hijyen sorunu ciddi boyuta ulaştı.",
            "Konteyner {sokak}'taki konuma çok uzak, insanlar yere bırakıyor çöpü.",
        ],
        "Cadde Temizliği": [
            "{sokak} {sure} süpürülmedi, yaprak ve çöp birikmiş.",
            "{ilce} {sokak} caddesi pis, bordürler çamurlu. Temizlik aracı hiç gelmiyor.",
            "{sure} cadde temizlenmedi {mahalle}'de. Yazık yani.",
            "Yağmurdan sonra {sokak} çamur bataklık oluyor, kimse temizlemiyor.",
            "{sokak} girişinde moloz yığını var, {sure} orada öyle duruyor.",
            # Park-Bahçe ve Çevre kategorisiyle örtüşen şablonlar
            "Sokak da pis park bitkileri de bakımsız, bu bölgede genel bir ihmal var.",
            "Çöp ve çevre kirliliği birlikte, {sokak} {sure} hem süpürülmüyor hem kokuyor.",
            # Yeni şablonlar
            "{sokak} caddesi {sure} süpürülmedi, sonbahar yaprakları birikim yaptı, kayma tehlikesi.",
            "Pazar yerinin ardından {sokak} berbat oldu, temizlik ekibi neden gelmedi?",
            "Yağmur sonrası {mahalle} {sokak}'ta çamur denizi oluştu. Temizlik şart.",
            "{sokak} caddesi her sabah aynı pis halde. Gece temizliği yapılmıyor mu?",
        ],
        "Haşere": [
            "{mahalle}'de fare ve böcek sorunu çok arttı, ilaçlama lazım.",
            "{sokak}'taki boş arsada kemirgenler türedi, komşu binalara geçiyor.",
            "Çöp konteynerleri etrafında hamam böceği var, ilaçlama yapılsın.",
            "{sure} haşere sorunu var {mahalle}'de, kimse ilgilenmiyor.",
            "Çocuklar parkta oynarken böceklerden kaçıyor. {mahalle} için ilaçlama talep ediyorum.",
            # Yeni şablonlar
            "{mahalle}'de fare gördük, kreş binası yakında, çok tehlikeli. İlaçlama şart.",
            "Kapalı dükkan {sokak}'ta böcek yuvasına döndü, açık alanlara yayılıyor.",
            "Yaz aylarında {sokak}'ta sivrisinek had safhaya çıktı, ilaçlama talep ediyoruz.",
            "Çöplerin zamanında toplanmaması haşere sorununun kaynağı. {mahalle} için önlem alınsın.",
        ],
        "İzmarit": [
            "{sokak}'ta izmarit yığını var, çöp kovaları yetmiyor.",
            "Ek çöp kovası konulsun {sokak}'a, insanlar yere atıyor her şeyi.",
            "{mahalle} {sokak}'ta sigara izmariti aşırı fazla, denetim lazım.",
            # Yeni şablonlar
            "{sokak}'a çöp kovası koyulursa izmarit sorunu azalır. Basit çözüm.",
            "Okul çıkışında {sokak}'ta izmarit yoğunluğu çocuk sağlığını tehdit ediyor.",
            "İzmarit dolu çöp kovaları taşıyor, gün içinde iki kez boşaltılsın.",
            "Sigara izmariti nedeniyle yangın çıkma riski var, {sokak}'ta kuru otlar birikmiş.",
        ],
    },

    # ── PARK-BAHÇE ───────────────────────────────────────────────────────────
    "Park-Bahçe": {
        "Oyun Alanı Hasarı": [
            "{mahalle} parkındaki salıncak kırılmış, çocuklar oynayamıyor.",
            "{sokak} yakınındaki oyun parkı {sure} bakımsız, ekipmanlar pas tutmuş.",
            "Kaydırak kırılmış, salıncak zincirleri kopmuş. {mahalle} parkı berbat olmuş.",
            "Çocuğum kaydıraktan düştü, alet çürümüş. {ilce} {mahalle} parkı için.",
            "{sure} park ekipmanları bozuk, hiç tamir edilmiyor. Ne zaman bakılacak?",
            "Park bakımsız kalmış, {mahalle}'deki çocukların oynayacak yeri yok artık.",
            "Oyun grubu {sure} kırık. Çocuk yaralanmadan bir önlem alınsın.",
            "{sokak} parkı {sure} harap. Yeni ekipman alınsın ya da tamiratlansın.",
            # Temizlik kategorisiyle örtüşen şablonlar
            "Park hem bozuk hem pis, çöp toplanmıyor, çocuklar giremez hale geldi.",
            "Oyun alanı harap ve kirli; temizlik ekibi de bakım ekibi de gelmiyor.",
            # Yeni şablonlar
            "Çocuğum salıncaktan düştü, zincir kopuktu. {mahalle} parkı için acil tamir.",
            "Park ekipmanları güneş altında yanıyor, çocuklar dokunmuyor. Gölgelik yapılsın.",
            "{mahalle} parkı yenilendi ama zemin hâlâ beton, çocuk düşünce yaralanıyor.",
            "Oyun alanındaki ahşap parçalar çürümüş, çivi fırlamış. {sokak} parkı tehlikeli.",
            "Engelli çocuklar için erişilebilir oyun ekipmanı istiyoruz {mahalle} parkına.",
        ],
        "Çim Biçilmiyor": [
            "Park çimleri {sure} biçilmedi, yabani otlar diz boyuna geldi.",
            "{mahalle} yeşil alanı çöle döndü, {sure} sulama ve bakım yok.",
            "Çimler çok uzadı {sokak} parkında, {sure} böyle. Böcek yuvası oldu.",
            "{sure} biçilmedi burası, insanlar oturmuyor artık parkta.",
            # Yeni şablonlar
            "Park çimleri o kadar uzadı ki yılan ya da böcek saklayabilir. {mahalle} parkı.",
            "Çim bakımsızlığı parkı çirkinleştiriyor, vatandaşlar artık kullanmıyor.",
            "Mahalledeki yeşil alan bitki değil çayır görünümünde, {sure} biçilmedi.",
            "Kış öncesi son bir biçim yapılmalı {mahalle} parkında, yaz boyunca ihmal edildi.",
        ],
        "Banklar Kırık": [
            "{sokak} parkındaki bankların çoğu kırık, oturulmuyor.",
            "Park bankı çürümüş, çivi fırlamış. {mahalle} parkı için.",
            "Yaşlılar oturacak yer bulamıyor. {sokak} parkı banksız kaldı.",
            "{sure} banka bakılmadı, yenilensin artık.",
            # Yeni şablonlar
            "Park bankı tahta kısmı çürümüş, oturunca dağılıyor. {mahalle} parkı için acil.",
            "Yaşlılar oturup dinlenecek yer arıyor, {sokak} parkı banksız, çok yazık.",
            "Metal bank boyadığı çürüdü, pas sokuyor ele. Yenileme şart.",
            "{mahalle} parkındaki {sayi} bankın tamamı kırık, yeni bank takılsın.",
        ],
        "Sulama Sorunu": [
            "Park bitkileri kuruyor, {mahalle}'de sulama sistemi çalışmıyor.",
            "{sokak} yeşil alanı {sure} sulanmadı, çiçekler öldü.",
            "Sulama bozulmuş, ağaçlar kurumak üzere. Bakılsın.",
            "{sure} sulama çalışmıyor {mahalle} parkında.",
            # Yeni şablonlar
            "Sulama sistemi bozukken çiçekler ekildi, hepsi öldü. {mahalle} parkı boşa harcandı.",
            "{sokak} çevresindeki ağaçlar sarardı, sulama yapılmıyor, kurtarılsın.",
            "Sulama saatleri yanlış, gündüz sıcakta yapılıyor, bitki zarar görüyor.",
            "Sprinkler arızası var {mahalle} parkında, otlar kuruyor, çözüm lazım.",
        ],
        "Ağaç Budama": [
            "{sokak}'taki ağaç dalları cadde lambasını kapatıyor, karanlık kalıyor.",
            "Ağaç dalları bina duvarına değiyor, hasar veriyor. {mahalle} için.",
            "{sokak} dalları büyümüş, tabelalar görünmüyor. Budama şart.",
            "Komşunun ağacı dala gelmiş, {sure} şikayet ediyoruz.",
            # Yeni şablonlar
            "Budama sezonu geçti, ağaç dalları tehlikeli şekilde sarktı. {sokak} için acil.",
            "Dallar {sokak}'taki kablolara değiyor, kısa devre riski var. Acil budama lazım.",
            "Ağaç dalı rüzgarda kırılıp düştü. {mahalle} parkında daha fazla hasar önlensin.",
            "{sokak}'taki ağaçlar çok büyümüş, ev duvarlarına sürünüyor, hasar veriyor.",
        ],
    },

    # ── ZABİTA ──────────────────────────────────────────────────────────────
    "Zabıta": {
        "İşgal": [
            "{sokak}'ta bir esnaf kaldırımı mallarıyla doldurmuş, yaya geçemiyor.",
            "Kaldırım işgal edilmiş {mahalle} {sokak}'ta, araç da üstüne çıkıyor.",
            "{sure} aynı kişi aynı yerde kaldırımı kaplıyor. Zabıta denetim yapmıyor mu?",
            "Tekerlekli sandalyeyle geçemiyorum kaldırımdan. {sokak}'ta işgal var.",
            # Ulaşım kategorisiyle örtüşen şablonlar
            "Kaldırım işgal altında, araçlar da yolu kapatıyor; hem yaya hem trafik sorunu.",
            "İşgal ve park ihlali iç içe, {sokak}'ta sürücü ve yayalar mağdur.",
            # Yeni şablonlar
            "{sokak}'ta market sahibi mallarla tüm kaldırımı kapladı, yaya geçemiyor.",
            "İşgalci esnaf uyarılmış ama {sure} devam ediyor. Zabıta neden tutanak kesmiyor?",
            "Kaldırım işgali yüzünden tekerlekli sandalyeli komşum {sokak}'tan geçemedi.",
            "Restoran masaları kaldırıma çıkmış, {sokak} yarı kapalı hale geldi.",
        ],
        "Seyyar Satıcı": [
            "{sokak} kavşağında seyyar satıcılar araçların arasında dolaşıyor, tehlikeli.",
            "{ilce} {sokak}'ta ruhsatsız satıcılar {sure} var, denetim yok.",
            "Seyyar satıcı trafiği engelliyor, kaza riski çok yüksek.",
            "{sure} aynı yerde, aynı ruhsatsız satıcı. Kimse bakmıyor mu?",
            # Yeni şablonlar
            "Seyyar satıcı {sokak} kavşağında dur-kalk yapıyor, kaza çıkartacak.",
            "Ruhsatsız satıcılar {mahalle}'de yerleşti, {sure} kimse müdahale etmiyor.",
            "Çocuklar okul çıkışında {sokak}'taki seyyar satıcıdan sağlıksız şeyler alıyor.",
            "Seyyar et satıcısı {sokak}'ta, sağlık ve ruhsat denetimi şart.",
        ],
        "Ruhsatsız İşletme": [
            "{sokak}'ta ruhsatsız işyeri var, gürültü ve koku yapıyor.",
            "{mahalle} {sokak}'ta ruhsatsız açılmış lokanta var, denetim lazım.",
            "Komşu dükkânın ruhsatı olduğundan şüpheliyim. Bakılsın.",
            "{sure} işyeri çalışıyor, ruhsatsız olduğu söyleniyor. Kontrol edilsin.",
            # Yeni şablonlar
            "Bodrum katta gece kulübü açılmış, ruhsatsız sanırım. {sokak} {mahalle}.",
            "Dükkan ruhsatı var mı diye sorduk, itelediler. {sokak}'ta denetim lazım.",
            "{sure} tabelasız işletme aynı yerde. Ruhsat durumu nedir?",
            "Kapalı çarşıda {sokak} bölümünde ruhsatsız gıda satıcısı var, sağlık riski.",
        ],
        "Gürültü": [
            "{ilce}'deki düğün salonu {sure} gece geç saate kadar çalışıyor.",
            "{sokak} {isyeri_turu} gece müzik çalıyor, uyku uyunmuyor.",
            "Sabaha kadar müzik çalıyorlar, {sure} böyle gidiyor. Zabıta görev yapmıyor mu?",
            # Çevre kategorisiyle örtüşen şablonlar
            "Ses kirliliği ve koku bir arada, {sokak}'taki {isyeri_turu} çevresel sorun yaratıyor.",
            "Gürültü kirliliği {sure} sürüyor, çevre sakinleri şikayetçi. Denetim bekliyoruz.",
            # Yeni şablonlar
            "Gece 4'e kadar müzik, {sokak} {isyeri_turu} saatine uymayan işletme, şikayet ediyoruz.",
            "Komşuların çocukları bu gürültüde uyuyamadı, okul ertesi günleri mağdur oluyor.",
            "Şikayetimize rağmen {sure} aynı gürültü. Zabıta müdahale etmedi mi?",
            "Düğün salonu {sure} gece 03:00'a kadar ses yapıyor, yasal sınırlar aşılıyor.",
        ],
        "Evcil Hayvan": [
            "{mahalle} {sokak}'ta başıboş köpekler var, çocuklar korkuyor.",
            "Parkta sahipsiz köpekler saldırıyor, {sure} böyle.",
            "{sokak}'ta kedi kolonisi var, aşılama yapılsın.",
            "Başıboş hayvanlar çöpleri karıştırıyor, {mahalle}'de çok arttı.",
            # Yeni şablonlar
            "{sokak}'taki başıboş köpekler birini ısırdı. Acil müdahale gerekiyor.",
            "Mama bırakılan köpekler toplandı ama aşılanmadan bırakıldı. {mahalle} için.",
            "Kedi-köpek artışı {mahalle}'de {sure} devam ediyor, kısırlaştırma şart.",
            "Parkta oynayan çocuklar köpeklerden kaçıyor, oyun alanı güvensiz hale geldi.",
        ],
    },

    # ── SU-KANALİZASYON ─────────────────────────────────────────────────────
    "Su-Kanalizasyon": {
        "Su Kesintisi": [
            "{mahalle}'de {sure} su yok. Bildirim bile yapılmadı.",
            "{sure} su kesik, temel ihtiyaçlarımızı karşılayamıyoruz. {mahalle} için.",
            "Plansız su kesintisi {sure} devam ediyor, yaşlı komşularım çok mağdur.",
            "Su ne zaman gelecek? {mahalle} {sure} bekliyor.",
            "{ilce} {mahalle}'de {sure} su yok. İnsan gibi yaşayamıyoruz.",
            "{sure} SU YOK! Kim yetkili bunu çözecek?",
            "Çocuklu aileyz, {sure} susuz kaldık. Lütfen çözüm.",
            "Su faturası ödenmiş ama su yok. {mahalle} {sure} böyle.",
            "Sular kesildi, kimse haber vermedi. {mahalle} için bilgi verilsin.",
            # Yeni şablonlar
            "{mahalle}'de su {sure} kesildi, hiçbir bildirim gelmedi, habersizce kesildi.",
            "Hasta yatağındayım, su yok. {mahalle} {sure} içme suyu yok, acil.",
            "Çok katlı binada su basıncı {sure} düşük, üst katlara su gitmiyor.",
            "Programlı kesinti denilen şey {sure} uzadı, saatler öncesinden haber verilmeli.",
            "Su kesintisi neden bu kadar sık? {mahalle}'de altyapı sorunu çözülmeli.",
        ],
        "Kanalizasyon Taşması": [
            "{sokak}'ta kanalizasyon taştı, pis su yola yayıldı. Sağlık tehlikesi var.",
            "Kanal taşması {sure} tekrarlanıyor {mahalle}'de. Kalıcı çözüm lazım.",
            "Yağmur sonrası {sokak} pis suyla doldu. Bu kabul edilemez.",
            "{mahalle} {sokak}'ta kanal kokusu ve pis su {sure} var.",
            "Pis su evime sızdı, kanalizasyon taştı. {sokak} acil.",
            # Altyapı kategorisiyle örtüşen şablonlar
            "Pis su yola taştı, zemin de çöküyor; yol hem kanalizasyon hem altyapı sorunu bir arada.",
            "Kaldırım ıslanmış ve çatlıyor, belki boru belki kanal sorunu, acilen incelenmeli.",
            # Yeni şablonlar
            "Yağmurla birlikte kanalizasyon her seferinde taşıyor. {sokak} için kalıcı çözüm lazım.",
            "Pis su otoparktaki araçlara kadar geldi, büyük hasar oluştu. {sokak} acil.",
            "Kanalizasyon taşması halk sağlığı tehlikesi yaratıyor. {mahalle} için acil eylem şart.",
            "Musluktan pis su rengi geliyor, kanal sistemi kirletmiş olabilir. Analiz yapılsın.",
        ],
        "Boru Patlaması": [
            "{sokak}'ta boru patladı, su fışkırıyor. Acil!",
            "Su yola akıyor, boru patlamış {mahalle} tarafında. Hemen bakılsın.",
            "{sokak}'ta yeraltından su kaynıyor, büyük kaçak var.",
            "Ana hat patlamış, {mahalle} tarafında. İvediyle müdahale gerekiyor.",
            "Boru patlak, su israfı devasa. {sokak} acil.",
            # Yeni şablonlar
            "Boru patlamış su yola taşıyor, {sokak}'ta araç geçemiyor. Acil müdahale lazım.",
            "Yeraltından fışkıran su asfaltı söktü, {sokak} {sure} kapandı.",
            "Ana su borusu patlamış, {mahalle} tüm günü susuz geçirecek. Acil ekip çağırın.",
            "Boru patlağı yüzünden su faturası 3 katına çıktı, hasar tazminatı istiyoruz.",
        ],
        "Pis Koku": [
            "{sokak}'tan {sure} kanalizasyon kokusu geliyor, dayanılmıyor.",
            "Kanal kokusu {mahalle}'de {sure} var. Bakım yapılsın.",
            "Sıcakta koku daha da beter oluyor, {sokak} {sure} böyle.",
            "{mahalle} genelinde pis koku var, kaynak kanalizasyon olmalı.",
            # Yeni şablonlar
            "Kanalizasyon kokusu evin içine bile giriyor {sokak}'ta {sure}. Dayanılmıyor.",
            "Yaz sıcağında koku hat safhaya ulaştı, {mahalle} {sokak} kanal bakımı şart.",
            "Kanal temizliği {sure} yapılmadı, koku giderek artıyor. Rutin bakım programı lazım.",
            "Rögar açık çünkü kapağı kırık, koku da bu yüzden çok fazla. {sokak} için acil.",
        ],
        "Sızıntı": [
            "{sokak}'ta su sayacından sızıntı var, inceleme lazım.",
            "Zemin altından su sızıyor {mahalle}'de, fatura da yüksek geldi.",
            "{sokak} {sure} sızıntı var, kaçak büyük olmalı.",
            "Su faturası iki katına çıktı, sızıntı şüphesi var. {sokak} kontrol edilsin.",
            # Yeni şablonlar
            "Zemin sürekli ıslak, {sokak}'ta su sızıntısı var. Fatura yüksek geldi, tespit yapılsın.",
            "Boru sızıntısı zemin altında devam edince çökme riski oluştu. {sokak} için inceleme.",
            "Su sayacı bağlantısında sızıntı var, tespitle onarım yapılsın. {mahalle}.",
            "{mahalle} yeşil alanı sürekli ıslak; sızıntı oraya mı gidiyor, incelenmeli.",
        ],
    },

    # ── İMAR-RUHSAT ─────────────────────────────────────────────────────────
    "İmar-Ruhsat": {
        "Kaçak İnşaat": [
            "{sokak}'ta ruhsatsız inşaat var, imar denetimi yapılsın.",
            "{mahalle} {sokak}'ta kaçak bina yapılıyor, {sure} devam ediyor.",
            "Komşu izin almadan kat çıkıyor, binanın sağlamlığından endişeleniyoruz.",
            "{sokak}'taki inşaatın ruhsatı yok galiba. Kontrol edilsin.",
            "Ruhsatsız inşaat {sure} devam ediyor, kimse durdurmadı.",
            # Çevre kategorisiyle örtüşen şablonlar
            "Kaçak inşaat toz duman çıkarıyor, çevre kirlendi, hem ruhsat hem çevre sorunu.",
            "{sokak}'ta izinsiz yapı var; imar planı ihlali ve çevre zararı birlikte söz konusu.",
            # Yeni şablonlar
            "{sokak}'ta gece yarısı beton döküldü, kaçak inşaatı gizlemeye çalışıyorlar.",
            "3 katlı ruhsatlı bina 6 kata çıktı. {mahalle} {sokak}'ta imar ihlali açık.",
            "Kaçak yapı tamam ama şantiye güvenliği de yok, çocuklar içine giriyor. {sokak}.",
            "Ruhsatsız yapı tamamlandı, belediye neden durdurmadı? {mahalle} {sokak} için.",
        ],
        "Ruhsatsız Tadilat": [
            "Komşu taşıyıcı duvarları yıktı, ruhsatsız. Bina güvenliği tehlikede.",
            "Dış cephe değişikliği yapılıyor {sokak}'ta, izin var mı bilmiyorum.",
            "{sokak}'ta apartmanda yetkisiz tadilat var, komşular şikayetçi.",
            # Yeni şablonlar
            "Komşu taşıyıcı kirişi yıktı ruhsatsız, bina sağlamlığından endişeleniyoruz.",
            "Çatıya teras ilave yapılıyor, statik hesap yapılmış mı? {mahalle} için şüphe.",
            "Ruhsatsız tadilat yıllarca sürdü, şimdi bina eğilmeye başladı. {sokak} acil.",
            "Dış cephe kaplaması değiştiriliyor ama izin var mı? {sokak}'taki bina.",
        ],
        "İmar İhlali": [
            "{sokak}'taki yapı imar planına aykırı, yükseklik fazla.",
            "{mahalle} {sokak}'ta bina çevre binalarla uyumsuz, imar ihlali var.",
            "İmar dışı yapılaşma {sure} devam ediyor, denetim yok.",
            # Yeni şablonlar
            "{sokak}'taki yapı imar planına aykırı, komşu binaya yasal mesafe yok.",
            "İmar ihlali defalarca şikayet edildi, {sure} müfettiş gelmedi.",
            "Yapı çevre görünümüne tamamen aykırı, estetik ve yasal sorun bir arada. {mahalle}.",
            "Ön bahçe mesafesi sıfırlandı, kaldırım alanına girildi. {sokak} için imar denetimi.",
        ],
        "Bina Yıkımı": [
            "{sokak}'taki metruk bina yıkılma tehlikesinde, çocuklar yakınında oynuyor.",
            "{mahalle}'deki terk edilmiş yapı hem tehlikeli hem estetik bozucu.",
            "Harap bina yıkılsın. {sokak}'ta öyle duruyor, tehlike saçıyor.",
            "Metruk yapıya giren çocuklar var, acil yıkılsın. {sokak} {mahalle}.",
            # Yeni şablonlar
            "Metruk bina içinde ateş yakılıyor, yangın tehlikesi var. {sokak} için acil yıkım.",
            "Harap bina çocukların oyun yeri olmuş, içine giriyorlar. {mahalle} için tehlike.",
            "Depremde risk tespiti yapılmış bina hâlâ yıkılmadı. {sokak} için prosedür ne?",
            "Boş bina {sure} duman tütüyor, itfaiye ve belediye bilgili mi?",
        ],
        "Kentsel Dönüşüm": [
            "Binamız riskli yapı kapsamında, kentsel dönüşüm süreci nasıl işler?",
            "{mahalle}'deki binam riskli çıktı, ne yapmam gerekiyor?",
            "Kentsel dönüşüm desteği hakkında bilgi almak istiyorum, {ilce} sakiniyim.",
            # Yeni şablonlar
            "Binamız riskli çıktı, kentsel dönüşüm için nereye başvuracağız? {ilce} sakiniyiz.",
            "Kentsel dönüşüm sürecinde kiracı hakları neler? Bilgi almak istiyoruz.",
            "{mahalle}'de deprem riski yüksek binalar var, kentsel dönüşüm hızlandırılsın.",
            "Dönüşüm için kat malikleri anlaşamıyor, nasıl çözüm üretilir? {mahalle} sakiniyiz.",
        ],
    },

    # ── SOSYAL HİZMETLER ────────────────────────────────────────────────────
    "Sosyal Hizmetler": {
        "Yaşlı Bakım": [
            "Yalnız yaşayan yaşlı komşum var, belediyenin bakım hizmetine ihtiyacı var.",
            "{ilce}'deki yaşlı vatandaş evde bakım hizmetine muhtaç, nasıl başvurabiliriz?",
            "Annem yaşlı ve hasta, evde bakım desteği talep etmek istiyorum.",
            # Yeni şablonlar
            "90 yaşındaki annem evde tek başına yaşıyor, bakım desteğine çok ihtiyacı var. {ilce}.",
            "Yaşlı komşum merdiven çıkamıyor, alışveriş yapamıyor. Evde bakım talep ediyoruz.",
            "Alzheimer hastası büyükannem için gündüz bakımevi var mı? {mahalle} sakiniyiz.",
            "Yaşlı bakım merkezi kapasitesi yetersiz, {ilce}'de uzun bekleme listesi var.",
        ],
        "Engelli Hizmet": [
            "{ilce}'de rampasız binalar çok, engelli komşum geçemiyor.",
            "Tekerlekli sandalyeyle toplu taşıma kullanamıyorum, düzenleme lazım.",
            "Engelli erişim sorunu {sokak}'ta, kaldırım rampaları yok.",
            # Yeni şablonlar
            "Kaldırım rampaları olmadan tekerlekli sandalye ile mahalle arası geçiş imkansız.",
            "Engelli vatandaş işyerine girerken yardım bulamıyor, erişilebilirlik denetimi lazım.",
            "{ilce}'de işitme engellilere yönelik hizmetler eksik, iletişim yardımı şart.",
            "Görme engelli yolcular için sesli anons sistemi toplu taşımada neden yok?",
        ],
        "Yoksulluk Yardımı": [
            "Geçim sıkıntısı yaşıyoruz, belediyenin yardım programlarına başvurmak istiyoruz.",
            "Yakacak yardımı başvurusu yapmak istiyorum, {ilce} sakiniyim.",
            "Sosyal yardım için nereye başvurmalıyım? {mahalle} mahallesindeyim.",
            "Düşük gelirli aileyiz, gıda yardımı mümkün mü?",
            # Yeni şablonlar
            "Kışın yakacak almak için para yok, belediyenin yakacak yardımına başvurmak istiyorum.",
            "3 çocuklu aileyiz, geçim sıkıntısı çok büyük. Hangi yardım programlarına başvurabiliriz?",
            "İş kaybettim, kira ve yiyecek yardımı için nereye gideyim? {mahalle} sakiniyim.",
        ],
        "Çocuk Hizmeti": [
            "Mahallemizde etüt merkezi var mı? Çocuklar için gerekli.",
            "{ilce}'de kreş hizmeti talep ediyorum, çalışan anneyim.",
            "Çocuk bakım desteği için başvuru nereden yapılır?",
            # Yeni şablonlar
            "Mahallemizde çocuk parkı var ama kreş ve etüt merkezi yok. {ilce} eksikliği.",
            "Çalışan ebeveynler için gündüz çocuk bakım hizmeti şart, {mahalle}'de açılsın.",
            "Yaz tatilinde çocuklar için ücretsiz etkinlik programı var mı belediyenin?",
        ],
        "Burs": [
            "Belediyenin burs programına başvurmak istiyorum, üniversite öğrencisiyim.",
            "Burs başvuru tarihi ve koşulları neler? {ilce} sakiniyim.",
            "Maddi durumu iyi olmayan başarılı öğrenciler için burs desteği lazım.",
            # Yeni şablonlar
            "Burs miktarı ve ödeme dönemleri hakkında bilgi alabilir miyim? {ilce} sakiniyim.",
            "Burs başvurusu için hangi belgeler gerekiyor? Başvuru tarihi ne zaman?",
            "Başarılı ama maddi sıkıntılı öğrenciler için burs kontenjanı artırılsın.",
        ],
    },

    # ── AYDINLATMA ───────────────────────────────────────────────────────────
    "Aydınlatma": {
        "Sokak Lambası": [
            "{sokak}'taki lambalar {sure} yanmıyor, gece karanlık oluyor, korkutucu.",
            "Sokak lambası {sure} arızalı {mahalle}'de. Hırsızlık arttı bu sebeple.",
            "{ilce} {sokak}'ta lambalar gündüz yanıyor gece yanmıyor. Sensör bozulmuş.",
            "{sure} {sokak} karanlık. Gece arabalar bile görmüyor birbirini.",
            "Lamba direği eğrilmiş, devrilme riski var. {sokak} için.",
            "{mahalle} {sokak}'ta aydınlatma yok denecek kadar az, {sure} böyle.",
            "Gece evden çıkamıyoruz, {sokak} zifiri karanlık, lamba {sure} yok.",
            # Ulaşım kategorisiyle örtüşen şablonlar
            "Gece karanlıkta kavşak tehlikeli, araçlar birbirini göremez, hem lamba hem trafik sorunu.",
            "Lamba yok, trafik işareti de silik, {sokak} gece geçilmez hale geldi.",
            # Yeni şablonlar
            "{sokak}'ta {sayi} lamba birden söndü, gece güvensiz hissettiriyor.",
            "Lamba direği devrilme tehlikesi var, {sokak}'ta eğik duruyor. Acil müdahale.",
            "Lambalar yanıp söndüğü için baş dönüyor. {sokak}'taki arıza giderilsin.",
            "Gece {sokak}'ta kimse yürümek istemiyor, karanlık tehlike yaratıyor, hırsızlık arttı.",
        ],
        "Park Aydınlatması": [
            "{mahalle} parkı gece tamamen karanlık, {sure} aydınlatma çalışmıyor.",
            "Park lambası {sure} arızalı, akşam park kullanılamıyor.",
            "Çocuklar parka gidemez oldu, çok karanlık. {mahalle} için.",
            # Yeni şablonlar
            "Park lambası {sure} bozuk, akşam parkı kullanamıyoruz. {mahalle} için.",
            "Çocuklar akşam parka gitsin istiyoruz ama aydınlatma yok. {sokak} parkı.",
            "Spor alanı lambası yok, egzersiz yapmak için gece çok zor. {mahalle} için.",
            "Park köşelerinde karanlık noktalar güvensizlik hissi veriyor. Ekstra lamba şart.",
        ],
        "Arıza": [
            "{sokak}'ta sık sık elektrik kesiliyor, altyapı sorunu var.",
            "{mahalle}'de elektrik {sure} sorunlu. Kalıcı çözüm lazım.",
            "Kablolardan kıvılcım çıktı, çok tehlikeli. {sokak} acil.",
            # Yeni şablonlar
            "{mahalle}'de kısa devre oldu, birkaç ev etkilendi. Kalıcı altyapı çözümü şart.",
            "Elektrik {sure} sık sık kesiliyor, elektronik cihazlar bozuluyor. {sokak} için.",
            "Sokak lambaları şebekedeki gerilim düşüklüğünden titreşiyor, arıza tespiti şart.",
        ],
        "Kablo Sorunu": [
            "{sokak}'ta elektrik kabloları sarkmış, düşme tehlikesi var.",
            "Kablo açıkta, {mahalle} {sokak}'ta. Elektrik çarpabilir.",
            "Toprak üstünde kopuk kablo var {sokak}'ta. Acil.",
            # Yeni şablonlar
            "{sokak}'ta kablo yere düşmüş, çocuklar oynarken yaklaşabilir. Acil!",
            "Kablo demet halinde sarkmış, araçların üstünden zar zor geçiyor. {sokak}.",
            "Kopuk kablo ucundan kıvılcım çıkıyor, yangın ya da elektrik çarpma riski.",
            "Eski kablolar değiştirilmeli, {mahalle} {sokak}'ta altyapı eskimiş.",
        ],
        "Tasarruf": [
            "{sokak}'ta lambalar çok erken kapanıyor, hâlâ trafik var.",
            "Aydınlatma süresi yetersiz, gece 10'da kapanıyor ama yayalar var.",
            "{sure} erken kapanıyor {sokak} lambaları, süre uzatılsın.",
            # Yeni şablonlar
            "Sokak lambaları karanlıkta erken kapanıyor, akşam yürüyüşü yapılamıyor.",
            "{sokak}'ta lambalar sabah 5'ten gündüz 9'a kadar yanıyor, enerji israfı.",
            "Tasarrufa geçildi ama karanlık saatler çok erken, güvenlik tehlike altında.",
            "LED dönüşümü söz verildi {mahalle} için, {sure} geçti, hâlâ bekliyoruz.",
        ],
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# BÖLÜM 5 — ÜRETİCİ SINIFI
# ══════════════════════════════════════════════════════════════════════════════

class SikayetVerisiUretici:
    """
    Gerçekçi sentetik Türkçe belediye şikayetleri üretir.
    7 yazım stili × şablon × gürültü = yüksek çeşitlilik.
    """

    def __init__(self, seed: int = RANDOM_SEED):
        random.seed(seed)
        np.random.seed(seed)
        self.ilce_listesi       = list(ILCELER.keys())
        self.ilce_agirliklari   = list(ILCELER.values())
        self.kategori_listesi   = list(KATEGORILER.keys())

    # ── public ──────────────────────────────────────────────────────────────
    def uret(self, n: int = DATA_SIZE) -> pd.DataFrame:
        kayitlar = []
        for _ in tqdm(range(n), desc="Şikayetler üretiliyor"):
            kayitlar.append(self._sikayet_uret())
        df = pd.DataFrame(kayitlar)
        df = df.sort_values("tarih").reset_index(drop=True)
        return df

    # ── private ─────────────────────────────────────────────────────────────
    def _sikayet_uret(self) -> dict:
        ilce     = self._ilce_sec()
        mahalle  = random.choice(MAHALLELER.get(ilce, ["Merkez"]))
        kategori = random.choice(self.kategori_listesi)
        alt_kat  = random.choice(KATEGORILER[kategori]["alt_kategoriler"])
        stil     = random.choices(STILLER, weights=STIL_AGIR)[0]
        ham_metin = self._ham_metin_uret(kategori, alt_kat, ilce, mahalle)
        metin    = stil_uygula(ham_metin, stil)
        oncelik  = self._oncelik_hesapla(kategori, metin)
        durum    = random.choices(DURUMLAR, weights=DURUM_AGIRLIKLARI)[0]
        tarih    = self._tarih_uret()

        return {
            "id":                   str(uuid.uuid4())[:8],
            "tarih":                tarih,
            "ilce":                 ilce,
            "mahalle":              mahalle,
            "kategori":             kategori,
            "alt_kategori":         alt_kat,
            "departman":            KATEGORILER[kategori]["departman"],
            "sikayet_metni":        metin,
            "yazim_stili":          stil,
            "oncelik":              oncelik,
            "oncelik_adi":          ONCELIK_SEVIYELERI[oncelik]["ad"],
            "durum":                durum,
            "kullanici_yasi":       self._yas_uret(),
            "kullanici_cinsiyet":   random.choices(["Erkek", "Kadın"],
                                                   weights=[0.55, 0.45])[0],
            "cozum_suresi_gun":     self._cozum_suresi_uret(oncelik, durum),
            "yil":                  tarih.year,
            "ay":                   tarih.month,
            "gun":                  tarih.day,
            "haftanin_gunu":        tarih.strftime("%A"),
            "mevsim":               self._mevsim_bul(tarih.month),
        }

    def _ilce_sec(self) -> str:
        total = sum(self.ilce_agirliklari)
        w = [x / total for x in self.ilce_agirliklari]
        return random.choices(self.ilce_listesi, weights=w)[0]

    def _ham_metin_uret(self, kategori: str, alt_kat: str,
                        ilce: str, mahalle: str) -> str:
        sablonlar = SABLONLAR.get(kategori, {}).get(alt_kat, [])
        if not sablonlar:
            return (f"{ilce} ilçesi {mahalle} mahallesinde {alt_kat} "
                    f"konusunda sorun yaşanmaktadır.")

        sablon = random.choice(sablonlar)
        doldurmalar = {
            "ilce":        ilce,
            "mahalle":     mahalle,
            "sokak":       random.choice(SOKAK_ISIMLERI),
            "cadde":       random.choice(SOKAK_ISIMLERI) + " Caddesi",
            "sure":        random.choice(SURE_IFADELERI),
            "hat_no":      random.choice(HAT_NUMARALARI),
            "isyeri_turu": random.choice(ISYERI_TURLERI),
            "sayi":        str(random.randint(2, 8)),
            "saat":        str(random.randint(22, 24)) + ":00",
            "yas":         str(random.randint(65, 90)),
            "no":          str(random.randint(1, 120)),
        }
        try:
            return sablon.format(**doldurmalar)
        except KeyError:
            return sablon

    def _oncelik_hesapla(self, kategori: str, metin: str) -> int:
        """Şikayetin önceliğini (1=Kritik … 4=Düşük) olasılıksal olarak atar.

        Gerçek bir triaj sisteminde öncelik dağılımı bir PİRAMİTtir:
        Kritik vakalar nadirdir, düşük öncelikli talepler çoğunluğu oluşturur.
        Bu yüzden öncelik deterministik değil, sinyale bağlı olasılıkla seçilir:
          - Güçlü aciliyet kelimesi (patlama, yangın…) → çoğunlukla Kritik/Yüksek
          - Orta aciliyet kelimesi (su kesinti, kanalizasyon…) → Yüksek/Orta ağırlıklı
          - Sinyal yoksa → kategorinin taban önceliğine göre gerçekçi yayılım
        Model böylece "her aciliyet kelimesi = Kritik" ezberi yerine
        olasılıksal bir öncelik sinyali öğrenir.
        """
        ml = metin.lower()

        # Yalnızca gerçekten can/mal güvenliği tehdidi içeren NADİR kelimeler
        # → Kritik. Bu kelimeler şablonlarda seyrek olduğu için Kritik sınıfı
        # doğal olarak küçük kalır (gerçekçi triaj piramidi). Deterministik
        # olduğundan model bu sinyali güvenilir biçimde öğrenebilir.
        GUCLU_KRITIK = ("patlama", "yangın", "çöküş", "elektrik çarpma",
                        "yaralı", "kaza", "boru patlad", "fışkır", "taştı")
        if any(kw in ml for kw in GUCLU_KRITIK):
            return 1

        # Daha yumuşak aciliyet kelimeleri (acil, tehlike, hasar, su kesinti,
        # kanalizasyon…) → Yüksek. Eskiden bunlar da Kritik sayılıp sınıfı
        # şişiriyordu; artık bir kademe aşağıda. Deterministik olduğundan
        # öncelik modeli bu sinyali güvenilir biçimde öğrenebilir.
        if (any(kw in ml for kw in KRITIK_KELIMELER) or
                any(kw in ml for kw in YUKSEK_KELIMELER)):
            return 2

        # Sinyalsiz şikayetler: kategori taban önceliğine yakın, küçük gürültü.
        # Sinyal yokken Kritik atanmaz (taban en az 2'ye çekilir) — böylece
        # Kritik sınıfı yalnızca gerçek aciliyet kelimelerinden gelir.
        base = max(2, KATEGORILER[kategori]["base_oncelik"])
        oncelik = int(round(base + random.gauss(0.15, 0.6)))
        return max(2, min(4, oncelik))

    def _tarih_uret(self) -> datetime:
        bitis    = datetime.now()
        baslang  = bitis - timedelta(days=365)
        return baslang + timedelta(
            days=random.randint(0, 365),
            hours=random.randint(7, 22),
            minutes=random.randint(0, 59),
        )

    def _yas_uret(self) -> int:
        return max(18, min(80, int(np.random.normal(44, 14))))

    def _cozum_suresi_uret(self, oncelik: int, durum: str):
        if durum not in ("Çözüldü", "Reddedildi"):
            return None
        mn, mx = COZUM_SURESI[oncelik]
        return random.randint(mn, mx)

    @staticmethod
    def _mevsim_bul(ay: int) -> str:
        if ay in (3, 4, 5):   return "İlkbahar"
        if ay in (6, 7, 8):   return "Yaz"
        if ay in (9, 10, 11): return "Sonbahar"
        return "Kış"


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from config import RAW_DATA_PATH
    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)

    uretici = SikayetVerisiUretici()
    df = uretici.uret(DATA_SIZE)
    df.to_csv(RAW_DATA_PATH, index=False, encoding="utf-8-sig")

    print(f"\n[OK] {len(df)} şikayet üretildi -> {RAW_DATA_PATH}")
    print(f"\nKategori dağılımı:\n{df['kategori'].value_counts()}")
    print(f"\nYazım stili dağılımı:\n{df['yazim_stili'].value_counts()}")
    print("\nÖrnek metinler:")
    for _, r in df.sample(5, random_state=42).iterrows():
        print(f"  [{r['yazim_stili']:10}] {r['sikayet_metni'][:90]}")
