"""
BelediyeAI - Tahmin (Inference) Modülü
Kaydedilmiş modeli yükleyerek yeni şikayetleri sınıflandırır.
"""

import os
import sys
import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (KATEGORILER, ONCELIK_SEVIYELERI,
                    CLASSIFIER_PATH, PRIORITY_MODEL_PATH)
from src.preprocessor import MetinOnIsleyici, metin_temizle


class SikayetTahminleyici:
    """
    Verilen Türkçe şikayet metnini alır;
    kategori, departman, öncelik ve güven skorunu döndürür.
    """

    def __init__(self):
        self.onisleyici  = MetinOnIsleyici.yukle()
        self.siniflandirici = joblib.load(CLASSIFIER_PATH)
        try:
            self.oncelik_modeli = joblib.load(PRIORITY_MODEL_PATH)
        except FileNotFoundError:
            self.oncelik_modeli = None

    def tahmin_et(self, metin: str) -> dict:
        """
        Tek bir şikayet metnini sınıflandırır.

        Returns
        -------
        dict:
            kategori, departman, oncelik, oncelik_adi,
            guven, sinif_olasiliklari
        """
        temiz = metin_temizle(metin)
        X = self.onisleyici.transform([temiz])

        # Kategori tahmini
        tahmin_encoded = self.siniflandirici.predict(X)[0]
        tahmin_kat     = self.onisleyici.decode_labels([tahmin_encoded])[0]
        departman      = KATEGORILER[tahmin_kat]["departman"]

        # Olasılık dağılımı
        sinif_olas = {}
        if hasattr(self.siniflandirici, "predict_proba"):
            probalar      = self.siniflandirici.predict_proba(X)[0]
            sinif_isimleri = self.onisleyici.decode_labels(
                self.siniflandirici.classes_
            )
            sinif_olas = dict(zip(sinif_isimleri.tolist(), probalar.tolist()))
            guven = float(probalar.max())
        else:
            guven = None

        # Öncelik tahmini
        if self.oncelik_modeli:
            oncelik = int(self.oncelik_modeli.predict(X)[0])
        else:
            oncelik = KATEGORILER[tahmin_kat]["base_oncelik"]
        oncelik = max(1, min(4, oncelik))

        return {
            "kategori":          tahmin_kat,
            "departman":         departman,
            "oncelik":           oncelik,
            "oncelik_adi":       ONCELIK_SEVIYELERI[oncelik]["ad"],
            "oncelik_renk":      ONCELIK_SEVIYELERI[oncelik]["renk"],
            "guven":             guven,
            "sinif_olasiliklari": sinif_olas,
        }

    def toplu_tahmin(self, metinler: list[str]) -> list[dict]:
        """Liste halinde metinleri toplu olarak tahmin eder."""
        return [self.tahmin_et(m) for m in metinler]

    def benzer_bul(self, metin: str, df, top_k: int = 5) -> list[dict]:
        """
        Eğitim verisindeki en benzer şikayetleri cosine similarity ile bulur.
        df: orijinal DataFrame (temiz_metin sütunu içermeli)
        """
        temiz = metin_temizle(metin)
        sorgu_vec = self.onisleyici.transform([temiz])

        from sklearn.metrics.pairwise import cosine_similarity
        df_temiz = df[df["temiz_metin"].notna()].copy()
        corpus_vec = self.onisleyici.transform(df_temiz["temiz_metin"].tolist())

        benzerlikler = cosine_similarity(sorgu_vec, corpus_vec)[0]
        top_idx = np.argsort(benzerlikler)[-top_k:][::-1]

        sonuclar = []
        for idx in top_idx:
            satir = df_temiz.iloc[idx]
            sonuclar.append({
                "metin":      satir["sikayet_metni"],
                "kategori":   satir["kategori"],
                "oncelik_adi": satir["oncelik_adi"],
                "durum":      satir["durum"],
                "benzerlik":  round(float(benzerlikler[idx]), 3),
            })
        return sonuclar


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tahminleyici = SikayetTahminleyici()
    test_metinler = [
        "Çankaya Balgat mahallesinde Atatürk sokağındaki su borusu patlamış, su yola fışkırıyor.",
        "Keçiören Etlik'teki çöpler 2 haftadır toplanmıyor, koku çıkıyor.",
        "Mamak'ta 45 numaralı otobüs 1 aydır çok geç geliyor.",
        "Çankaya Ayrancı'daki parkın oyun grubu kırık, çocuklar oynayamıyor.",
        "Zabıta denetimi talep ediyorum, komşum ruhsatsız işyeri açmış.",
    ]
    for metin in test_metinler:
        sonuc = tahminleyici.tahmin_et(metin)
        print(f"\nMetin: {metin[:60]}...")
        print(f"   Kategori  : {sonuc['kategori']}")
        print(f"   Departman : {sonuc['departman']}")
        print(f"   Öncelik   : {sonuc['oncelik_adi']} ({sonuc['oncelik']})")
        if sonuc["guven"]:
            print(f"   Güven     : %{sonuc['guven']*100:.1f}")
