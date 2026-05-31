"""
BelediyeAI - Model Eğitim Modülü
─────────────────────────────────
Eğitilen modeller:
  1. Logistic Regression   — hızlı, yorumlanabilir doğrusal model
  2. LinearSVC (Calib.)    — metin sınıflandırmada en iyi genellikle
  3. Complement Naive Bayes— Türkçe gibi morfolojik dillerde güçlü
  4. SGD Classifier        — büyük veri için stochastic gradient descent
  5. Random Forest         — karar ağaçlarının topluluğu
  6. Voting Ensemble       — yukarıdakilerin ağırlıklı oyu

Her model 5-fold cross-validation ile değerlendirilir.
En yüksek validation F1 skoru alan model kalıcı olarak kaydedilir.
Ayrıca öncelik tahmini (1-4) için ayrı bir model eğitilir.
"""

import os
import sys
import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")          # GUI olmayan ortamlar için
import matplotlib.pyplot as plt
from typing import Any

from sklearn.linear_model     import LogisticRegression, SGDClassifier
from sklearn.svm              import LinearSVC
from sklearn.ensemble         import (RandomForestClassifier, VotingClassifier)
from sklearn.naive_bayes      import ComplementNB
from sklearn.calibration      import CalibratedClassifierCV
from sklearn.model_selection  import (StratifiedKFold, cross_val_score,
                                      learning_curve)
from sklearn.metrics          import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (MODEL_DIR, CLASSIFIER_PATH, PRIORITY_MODEL_PATH,
                    RANDOM_SEED, EVAL_DIR)

# ─── Model Tanımları ──────────────────────────────────────────────────────────

def modelleri_tanimla() -> dict[str, Any]:
    """Eğitilecek tüm sınıflandırıcı modellerini döndürür.

    Her model, TF-IDF sparse matrix üzerinde çalışmak üzere seçilmiştir.
    Dense algoritmalar (XGBoost, GradientBoosting) sparse veriye uygun
    olmadığından dahil edilmemiştir.
    """
    return {
        # ── Doğrusal Modeller ──────────────────────────────────────────────
        "Logistic Regression": LogisticRegression(
            C=5.0,             # Regularization katsayısının tersi; yüksek C → az ceza
            max_iter=1000,
            random_state=RANDOM_SEED,
            solver="saga",     # Büyük ve sparse veri için optimize edilmiş solver
        ),
        "LinearSVC": CalibratedClassifierCV(
            LinearSVC(
                C=1.0,
                max_iter=3000,
                random_state=RANDOM_SEED,
                class_weight="balanced",  # Az örnekli sınıflara daha fazla ağırlık
            ),
            cv=3,              # Calibration için 3-fold
        ),
        # ── Stokastik Gradient Descent ────────────────────────────────────
        # LinearSVC ile benzer ama minibatch ile eğitilir → büyük veri için hızlı
        "SGD Classifier": CalibratedClassifierCV(
            SGDClassifier(
                loss="modified_huber",   # Olasılık çıktısı için gerekli
                alpha=1e-4,
                max_iter=200,
                random_state=RANDOM_SEED,
                class_weight="balanced",
                n_jobs=-1,
            ),
            cv=3,
        ),
        # ── Olasılıksal Model ─────────────────────────────────────────────
        "Complement NB": ComplementNB(
            alpha=0.3,         # Laplace smoothing; 0.3, seyrek TF-IDF için iyi
        ),
        # ── Ağaç Topluluğu ────────────────────────────────────────────────
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=3,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }


def oncelik_modeli_tanimla() -> Any:
    """
    Öncelik tahmini için CalibratedLinearSVC.
    GradientBoosting'den ~20x hızlı, sparse TF-IDF ile iyi çalışır.
    """
    return CalibratedClassifierCV(
        LinearSVC(C=0.5, max_iter=2000, random_state=RANDOM_SEED,
                  class_weight="balanced"),
        cv=3,
    )


# ─── Eğitim ───────────────────────────────────────────────────────────────────

class ModelEgitici:
    """
    Cross-validation ile birden fazla modeli eğitir,
    en iyi modeli seçer ve Voting Ensemble oluşturur.
    """

    def __init__(self):
        self.modeller       = modelleri_tanimla()
        self.sonuclar       = {}
        self.en_iyi_model   = None
        self.en_iyi_isim    = None
        self.ensemble_model = None
        self.oncelik_modeli = None

    # ── Kategori Sınıflandırıcısı ────────────────────────────────────────────
    def egit(self, X_train, y_train, X_val, y_val):
        print("\n" + "="*55)
        print(" Kategori Sınıflandırıcı Eğitimi")
        print("="*55)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        en_iyi_skor = -1

        for isim, model in self.modeller.items():
            print(f"\n> {isim} eğitiliyor...", end=" ", flush=True)
            model.fit(X_train, y_train)

            # Validation accuracy
            val_pred = model.predict(X_val)
            val_acc  = accuracy_score(y_val, val_pred)
            val_f1   = f1_score(y_val, val_pred, average="weighted")

            # CV (train üzerinde)
            try:
                cv_scores = cross_val_score(model, X_train, y_train,
                                            cv=cv, scoring="f1_weighted",
                                            n_jobs=-1)
                cv_mean = cv_scores.mean()
            except Exception:
                cv_mean = val_f1

            self.sonuclar[isim] = {
                "val_accuracy": round(val_acc, 4),
                "val_f1":       round(val_f1,  4),
                "cv_f1_mean":   round(cv_mean, 4),
            }

            print(f"  Val Acc: {val_acc:.3f}  |  Val F1: {val_f1:.3f}  |  CV F1: {cv_mean:.3f}")

            if val_f1 > en_iyi_skor:
                en_iyi_skor    = val_f1
                self.en_iyi_model = model
                self.en_iyi_isim  = isim

        print(f"\n[BEST] En iyi model: {self.en_iyi_isim}  (Val F1 = {en_iyi_skor:.4f})")

        # Voting Ensemble (LR + SVC + NB)
        self._ensemble_olustur(X_train, y_train, X_val, y_val)

    def _ensemble_olustur(self, X_train, y_train, X_val, y_val):
        """Kalibrasyon destekli Voting Ensemble."""
        print("\n> Voting Ensemble oluşturuluyor...", end=" ", flush=True)

        lr  = LogisticRegression(C=5.0, max_iter=1000,
                                 random_state=RANDOM_SEED, solver="saga")
        svc = CalibratedClassifierCV(
                LinearSVC(C=1.0, max_iter=3000,
                          random_state=RANDOM_SEED, class_weight="balanced"),
                cv=3)
        nb  = ComplementNB(alpha=0.3)

        ensemble = VotingClassifier(
            estimators=[("lr", lr), ("svc", svc), ("nb", nb)],
            voting="soft",
            weights=[2, 2, 1],
        )
        ensemble.fit(X_train, y_train)

        val_pred = ensemble.predict(X_val)
        ens_f1   = f1_score(y_val, val_pred, average="weighted")
        ens_acc  = accuracy_score(y_val, val_pred)

        print(f"  Val Acc: {ens_acc:.3f}  |  Val F1: {ens_f1:.3f}")

        self.sonuclar["Voting Ensemble"] = {
            "val_accuracy": round(ens_acc, 4),
            "val_f1":       round(ens_f1,  4),
            "cv_f1_mean":   None,
        }

        # Ensemble en iyiyi geçiyorsa onu seç
        if ens_f1 > max(v["val_f1"] for v in self.sonuclar.values()
                        if v.get("val_f1") is not None
                        and v is not self.sonuclar["Voting Ensemble"]):
            self.en_iyi_model = ensemble
            self.en_iyi_isim  = "Voting Ensemble"
            print("  -> Ensemble en iyi model olarak seçildi.")

        self.ensemble_model = ensemble

    # ── Öncelik Modeli ───────────────────────────────────────────────────────
    def oncelik_egit(self, X_train, y_onc_train, X_val, y_onc_val):
        print("\n" + "="*55)
        print(" Öncelik Sınıflandırıcı Eğitimi")
        print("="*55)
        self.oncelik_modeli = oncelik_modeli_tanimla()
        self.oncelik_modeli.fit(X_train, y_onc_train)
        val_pred = self.oncelik_modeli.predict(X_val)
        acc = accuracy_score(y_onc_val, val_pred)
        f1  = f1_score(y_onc_val, val_pred, average="weighted")
        print(f"  Val Acc: {acc:.3f}  |  Val F1: {f1:.3f}")

    # ── Öğrenme Eğrisi ───────────────────────────────────────────────────────
    def ogrenme_egrisi_kaydet(self, X_train, y_train):
        """En iyi modelin öğrenme eğrisini hesaplar ve PNG olarak kaydeder.

        Öğrenme eğrisi (learning curve) şunu gösterir:
          - X ekseni: eğitim için kullanılan örnek sayısı
          - Y ekseni: F1 skoru (train ve validation)
          - İki çizgi birbirine yaklaşıyorsa model iyi genelleştiriyor demektir
          - Aralarında büyük boşluk varsa overfitting (ezberleme) var demektir
        """
        print("\n> Öğrenme eğrisi hesaplanıyor...", end=" ", flush=True)
        os.makedirs(EVAL_DIR, exist_ok=True)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        train_sizes, train_scores, val_scores = learning_curve(
            self.en_iyi_model, X_train, y_train,
            cv=cv,
            scoring="f1_weighted",
            train_sizes=np.linspace(0.1, 1.0, 8),
            n_jobs=-1,
        )

        train_mean = train_scores.mean(axis=1)
        train_std  = train_scores.std(axis=1)
        val_mean   = val_scores.mean(axis=1)
        val_std    = val_scores.std(axis=1)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(train_sizes, train_mean, "o-", color="steelblue",
                label="Eğitim F1")
        ax.fill_between(train_sizes,
                        train_mean - train_std, train_mean + train_std,
                        alpha=0.15, color="steelblue")
        ax.plot(train_sizes, val_mean, "s-", color="tomato",
                label="Doğrulama F1 (CV)")
        ax.fill_between(train_sizes,
                        val_mean - val_std, val_mean + val_std,
                        alpha=0.15, color="tomato")
        ax.set_xlabel("Eğitim Örnek Sayısı", fontsize=11)
        ax.set_ylabel("F1 Skoru (Weighted)", fontsize=11)
        ax.set_title(f"Öğrenme Eğrisi — {self.en_iyi_isim}",
                     fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(0, 1.05)
        plt.tight_layout()

        kayit_yolu = os.path.join(EVAL_DIR, "ogrenme_egrisi.png")
        plt.savefig(kayit_yolu, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  kaydedildi -> {kayit_yolu}")

    # ── Kaydetme ─────────────────────────────────────────────────────────────
    def kaydet(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        os.makedirs(EVAL_DIR,  exist_ok=True)

        # Seçilen en iyi sınıflandırıcı
        joblib.dump(self.en_iyi_model, CLASSIFIER_PATH)
        print(f"\n[OK] Kategori modeli kaydedildi -> {CLASSIFIER_PATH}")

        # Öncelik modeli
        if self.oncelik_modeli:
            joblib.dump(self.oncelik_modeli, PRIORITY_MODEL_PATH)
            print(f"[OK] Öncelik modeli kaydedildi -> {PRIORITY_MODEL_PATH}")

        # Tüm model karşılaştırma sonuçlarını JSON'a yaz
        sonuc_dosya = os.path.join(EVAL_DIR, "model_karsilastirma.json")
        with open(sonuc_dosya, "w", encoding="utf-8") as f:
            json.dump({
                "en_iyi_model": self.en_iyi_isim,
                "modeller":     self.sonuclar,
            }, f, ensure_ascii=False, indent=2)
        print(f"[OK] Model karşılaştırma sonuçları -> {sonuc_dosya}")

    def rapor_yazdir(self):
        print("\n" + "="*55)
        print(f"{'Model':<25} {'Val Acc':>8} {'Val F1':>8} {'CV F1':>8}")
        print("-"*55)
        for isim, s in self.sonuclar.items():
            cv = f"{s['cv_f1_mean']:.4f}" if s["cv_f1_mean"] else "  -   "
            star = " *" if isim == self.en_iyi_isim else ""
            print(f"{isim:<25} {s['val_accuracy']:>8.4f} {s['val_f1']:>8.4f} {cv:>8}{star}")
        print("="*55)
