"""
BelediyeAI - Ana Pipeline
Veri üretiminden model eğitimine ve değerlendirmeye kadar tüm adımları çalıştırır.

Kullanım:
    python run_pipeline.py              # Tüm adımlar
    python run_pipeline.py --step data  # Sadece veri üret
    python run_pipeline.py --step train # Sadece eğit
    python run_pipeline.py --step eval  # Sadece değerlendir
"""

import os
import sys
import io
import argparse
import numpy as np
import pandas as pd

# Windows konsolunda Türkçe + özel karakter sorununu çöz
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Proje kökünü Python yoluna ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (RAW_DATA_PATH, PROCESSED_DATA, DATA_SIZE, EVAL_DIR,
                    MODEL_DIR, RANDOM_SEED)
from src.data_generator import SikayetVerisiUretici
from src.preprocessor   import MetinOnIsleyici, veri_hazirla, veri_bol
from src.trainer        import ModelEgitici
from src.evaluator      import ModelDegerlendiricisi


# ─── Adım 1: Veri Üretimi ─────────────────────────────────────────────────────

def adim_veri_uret():
    print("\n" + "="*60)
    print("  ADIM 1 - Sentetik Veri Üretimi")
    print("="*60)

    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)
    uretici = SikayetVerisiUretici()
    df = uretici.uret(DATA_SIZE)
    df.to_csv(RAW_DATA_PATH, index=False, encoding="utf-8-sig")
    print(f"\n[OK] {len(df)} şikayet üretildi -> {RAW_DATA_PATH}")
    return df


# ─── Adım 2: Ön İşleme ────────────────────────────────────────────────────────

def adim_onisleme(df: pd.DataFrame | None = None):
    print("\n" + "="*60)
    print("  ADIM 2 - Metin Ön İşleme ve Vektörizasyon")
    print("="*60)

    if df is None:
        df = pd.read_csv(RAW_DATA_PATH)

    df_temiz = veri_hazirla(df)
    os.makedirs(os.path.dirname(PROCESSED_DATA), exist_ok=True)
    df_temiz.to_csv(PROCESSED_DATA, index=False, encoding="utf-8-sig")
    print(f"[OK] İşlenmiş veri kaydedildi -> {PROCESSED_DATA}  ({len(df_temiz)} satır)")

    # Veriyi böl
    bolmeler = veri_bol(df_temiz)
    (X_train, X_val, X_test,
     y_kat_train, y_kat_val, y_kat_test,
     y_onc_train, y_onc_val, y_onc_test) = bolmeler

    print(f"\n  Eğitim    : {len(X_train):>5}")
    print(f"  Doğrulama : {len(X_val):>5}")
    print(f"  Test      : {len(X_test):>5}")

    # ── Eğitim seti etiket gürültüsü ──────────────────────────────────────────
    # Gerçek dünyada anotasyonlar %8-12 belirsiz/tartışmalı olur.
    # Bu gürültü YALNIZCA eğitim setine uygulanır; test seti temiz kalır.
    # Komşu kategoriler arası geçişler gerçek vakaları simüle eder.
    KOMSU_KATEGORILER = {
        "Altyapı":         ["Ulaşım", "Su-Kanalizasyon", "Çevre"],
        "Ulaşım":          ["Altyapı", "Zabıta", "Aydınlatma"],
        "Çevre":           ["Zabıta", "İmar-Ruhsat", "Temizlik"],
        "Temizlik":        ["Çevre", "Park-Bahçe", "Zabıta"],
        "Park-Bahçe":      ["Temizlik", "Altyapı", "Çevre"],
        "Zabıta":          ["Çevre", "Ulaşım", "İmar-Ruhsat"],
        "Su-Kanalizasyon": ["Altyapı", "Çevre", "Ulaşım"],
        "İmar-Ruhsat":     ["Çevre", "Altyapı", "Zabıta"],
        "Sosyal Hizmetler":["Zabıta", "Temizlik"],
        "Aydınlatma":      ["Altyapı", "Ulaşım", "Park-Bahçe"],
    }
    GURULTU_ORANI = 0.11   # %11 etiket gürültüsü → beklenen test accuracy ~%88-93
    rng = np.random.default_rng(RANDOM_SEED + 7)
    gurultu_mask = rng.random(len(y_kat_train)) < GURULTU_ORANI
    y_kat_train_g = np.array(y_kat_train, dtype=object)
    for idx in np.where(gurultu_mask)[0]:
        kat = y_kat_train_g[idx]
        komsu_list = KOMSU_KATEGORILER.get(kat, [kat])
        y_kat_train_g[idx] = rng.choice(komsu_list)
    gurultu_n = int(gurultu_mask.sum())
    print(f"\n  [i] Eğitim seti etiket gürültüsü: {gurultu_n} örnek "
          f"({gurultu_n/len(y_kat_train)*100:.1f}%) komşu kategoriye çevrildi.")

    # Vektörizasyon
    print("\n> TF-IDF vektörizasyonu başlıyor...")
    onisleyici = MetinOnIsleyici()
    X_train_vec, y_train_enc = onisleyici.fit_transform(X_train, y_kat_train_g)
    X_val_vec   = onisleyici.transform(X_val)
    X_test_vec  = onisleyici.transform(X_test)
    y_val_enc   = onisleyici.encode_labels(y_kat_val)
    y_test_enc  = onisleyici.encode_labels(y_kat_test)

    print(f"  Özellik boyutu: {X_train_vec.shape[1]}")

    onisleyici.kaydet()

    return (onisleyici,
            X_train_vec, X_val_vec, X_test_vec,
            y_train_enc, y_val_enc, y_test_enc,
            y_onc_train, y_onc_val, y_onc_test,
            df_temiz)


# ─── Adım 3: Model Eğitimi ────────────────────────────────────────────────────

def adim_egit(onisleyici, X_train, X_val, X_test,
              y_kat_train, y_kat_val,
              y_onc_train, y_onc_val):
    print("\n" + "="*60)
    print("  ADIM 3 - Model Eğitimi")
    print("="*60)

    egitici = ModelEgitici()
    egitici.egit(X_train, y_kat_train, X_val, y_kat_val)
    egitici.oncelik_egit(X_train, y_onc_train, X_val, y_onc_val)
    egitici.rapor_yazdir()
    egitici.ogrenme_egrisi_kaydet(X_train, y_kat_train)
    egitici.kaydet()
    return egitici


# ─── Adım 4: Değerlendirme ────────────────────────────────────────────────────

def adim_degerlendir(egitici, onisleyici, X_test, y_kat_test_enc,
                     y_onc_test=None):
    print("\n" + "="*60)
    print("  ADIM 4 - Model Değerlendirme")
    print("="*60)

    from config import KATEGORILER
    sinif_isimleri = sorted(KATEGORILER.keys())

    degerlendirici = ModelDegerlendiricisi(
        model=egitici.en_iyi_model,
        onisleyici=onisleyici,
        sinif_isimleri=sinif_isimleri,
    )

    metrikler, y_true, y_pred = degerlendirici.degerlendir(X_test, y_kat_test_enc)
    degerlendirici.confusion_matrix_ciz(y_true, y_pred)
    degerlendirici.sinif_f1_ciz(y_true, y_pred)
    degerlendirici.feature_importance_ciz()

    # Öncelik modeli değerlendirmesi
    if y_onc_test is not None and hasattr(egitici, "oncelik_modeli"):
        degerlendirici.oncelik_cm_ciz(egitici.oncelik_modeli, X_test, y_onc_test)

    degerlendirici.metrikleri_kaydet(metrikler)

    print("\n[OK] Değerlendirme tamamlandı.")
    print(f"     Sonuçlar -> {EVAL_DIR}/")


# ─── Argparse & Main ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BelediyeAI Pipeline")
    parser.add_argument("--step", choices=["data", "train", "eval", "all"],
                        default="all",
                        help="Çalıştırılacak adım (varsayılan: all)")
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR,  exist_ok=True)

    if args.step in ("data", "all"):
        df = adim_veri_uret()
    else:
        df = None

    # ── train / all: vektörizatörü yeniden fit et ve kaydet ───────────────────
    if args.step in ("train", "all"):
        result = adim_onisleme(df)
        (onisleyici,
         X_train, X_val, X_test,
         y_kat_train, y_kat_val, y_kat_test,
         y_onc_train, y_onc_val, _y_onc_test,
         _df) = result

    # ── eval-only: vektörizatörü diskten yükle, yeniden fit ETME ──────────────
    elif args.step == "eval":
        import joblib
        from src.preprocessor import MetinOnIsleyici, veri_hazirla, veri_bol
        from config           import CLASSIFIER_PATH, PRIORITY_MODEL_PATH

        # Veri yükle ve böl (vektörizatör FIT'i olmadan)
        df_raw = pd.read_csv(RAW_DATA_PATH)
        df_temiz = veri_hazirla(df_raw)
        (_, _, X_test,
         _, _, y_kat_test,
         _, _, _y_onc_test) = veri_bol(df_temiz)

        # Kaydedilmiş vektörizatörü yükle (modelle eşleşen)
        onisleyici = MetinOnIsleyici.yukle()
        X_test_vec = onisleyici.transform(X_test)
        y_test_enc = onisleyici.encode_labels(y_kat_test)

        # Kaydedilmiş modeli yükle
        model_yuklu = joblib.load(CLASSIFIER_PATH)
        try:
            oncelik_yuklu = joblib.load(PRIORITY_MODEL_PATH)
        except Exception:
            oncelik_yuklu = None

        class _FakeEgitici:
            en_iyi_model   = model_yuklu
            oncelik_modeli = oncelik_yuklu

        adim_degerlendir(_FakeEgitici(), onisleyici,
                         X_test_vec, y_test_enc, y_onc_test=_y_onc_test)
        # eval-only tamamlandı, main'in geri kalanı atlanır
        print("\n\n[OK] Pipeline tamamlandı!")
        print("     Dashboard'u başlatmak için:")
        print("     streamlit run dashboard/app.py\n")
        return

    if args.step in ("train", "all"):
        egitici = adim_egit(
            onisleyici,
            X_train, X_val, X_test,
            y_kat_train, y_kat_val,
            y_onc_train, y_onc_val,
        )

    if args.step == "all":
        adim_degerlendir(egitici, onisleyici, X_test, y_kat_test,
                         y_onc_test=_y_onc_test)

    print("\n\n[OK] Pipeline tamamlandı!")
    print("     Dashboard'u başlatmak için:")
    print("     streamlit run dashboard/app.py\n")


if __name__ == "__main__":
    main()
