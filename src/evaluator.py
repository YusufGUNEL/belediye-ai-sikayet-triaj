"""
BelediyeAI - Model Değerlendirme Modülü
────────────────────────────────────────
Üretilen çıktılar:
  evaluation/confusion_matrix.png    — Kategori sınıflandırıcı karışıklık matrisi
  evaluation/oncelik_cm.png          — Öncelik modeli karışıklık matrisi
  evaluation/sinif_f1.png            — Sınıf bazlı F1 çubuk grafiği
  evaluation/feature_importance.png  — En önemli kelimeler (sınıf bazlı)
  evaluation/metrics.json            — Tüm sayısal metrikler
"""

import os
import sys
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (EVAL_DIR, CONFUSION_MATRIX_PATH, METRICS_PATH,
                    FEATURE_IMP_PATH, FEATURE_NAMES_PATH)

# ─── Değerlendirici Sınıfı ───────────────────────────────────────────────────

class ModelDegerlendiricisi:

    def __init__(self, model, onisleyici, sinif_isimleri: list[str]):
        self.model          = model
        self.onisleyici     = onisleyici
        self.sinif_isimleri = sinif_isimleri

    # ── Test Değerlendirme ───────────────────────────────────────────────────
    def degerlendir(self, X_test, y_test_encoded) -> dict:
        y_pred = self.model.predict(X_test)
        y_true_isim = self.onisleyici.decode_labels(y_test_encoded)
        y_pred_isim = self.onisleyici.decode_labels(y_pred)

        acc = accuracy_score(y_test_encoded, y_pred)
        f1  = f1_score(y_test_encoded, y_pred, average="weighted")
        f1_macro = f1_score(y_test_encoded, y_pred, average="macro")

        rapor = classification_report(
            y_true_isim, y_pred_isim, output_dict=True
        )

        # ── Confusion Matrix (sınıf sırası: sorted kategori isimleri) ───────
        from sklearn.metrics import confusion_matrix as sk_cm
        labels_sorted = self.sinif_isimleri
        cm = sk_cm(y_true_isim, y_pred_isim, labels=labels_sorted)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        # ── Sınıf Bazlı TP / FP / FN ─────────────────────────────────────
        sinif_detay = {}
        for i, sinif_adi in enumerate(labels_sorted):
            tp = int(cm[i, i])
            fp = int(cm[:, i].sum()) - tp   # sütun toplamı - köşegen
            fn = int(cm[i, :].sum()) - tp   # satır toplamı - köşegen
            sup = int(cm[i, :].sum())
            sinif_rapor = rapor.get(sinif_adi, {})
            sinif_detay[sinif_adi] = {
                "tp":        tp,
                "fp":        fp,
                "fn":        fn,
                "precision": round(sinif_rapor.get("precision", 0), 4),
                "recall":    round(sinif_rapor.get("recall",    0), 4),
                "f1":        round(sinif_rapor.get("f1-score",  0), 4),
                "support":   sup,
            }

        metrikler = {
            "test_accuracy":    round(acc,      4),
            "test_f1_weighted": round(f1,       4),
            "test_f1_macro":    round(f1_macro, 4),
            "per_class": {k: v for k, v in rapor.items()
                          if k not in ("accuracy", "macro avg", "weighted avg")},
            # Yeni: sınıf bazlı TP/FP/FN detayı
            "sinif_detay": sinif_detay,
            # Yeni: confusion matrix verisi (Dashboard Plotly için)
            "confusion_matrix": {
                "labels":      labels_sorted,
                "matrix":      cm.tolist(),
                "matrix_norm": [[round(v, 4) for v in row]
                                for row in cm_norm.tolist()],
            },
        }

        print("\n" + "="*60)
        print(" Test Seti Sonuçları")
        print("="*60)
        print(f"  Accuracy       : {acc:.4f}")
        print(f"  F1 (ağırlıklı) : {f1:.4f}")
        print(f"  F1 (macro)     : {f1_macro:.4f}")
        print("\n Sınıf bazlı raporlar:")
        print(classification_report(y_true_isim, y_pred_isim))

        return metrikler, y_true_isim, y_pred_isim

    # ── Confusion Matrix Grafiği ─────────────────────────────────────────────
    def confusion_matrix_ciz(self, y_true, y_pred):
        os.makedirs(EVAL_DIR, exist_ok=True)
        cm   = confusion_matrix(y_true, y_pred, labels=self.sinif_isimleri)
        # Normalize
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        # Ham sayı
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=self.sinif_isimleri,
                    yticklabels=self.sinif_isimleri,
                    ax=axes[0], linewidths=0.5)
        axes[0].set_title("Confusion Matrix (Sayı)", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Tahmin Edilen")
        axes[0].set_ylabel("Gerçek")
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].tick_params(axis="y", rotation=0)

        # Normalize
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
                    xticklabels=self.sinif_isimleri,
                    yticklabels=self.sinif_isimleri,
                    ax=axes[1], linewidths=0.5)
        axes[1].set_title("Confusion Matrix (Normalize)", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Tahmin Edilen")
        axes[1].set_ylabel("Gerçek")
        axes[1].tick_params(axis="x", rotation=45)
        axes[1].tick_params(axis="y", rotation=0)

        plt.suptitle("BelediyeAI — Kategori Sınıflandırıcı Performansı",
                     fontsize=15, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(CONFUSION_MATRIX_PATH, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[OK] Confusion matrix kaydedildi -> {CONFUSION_MATRIX_PATH}")

    # ── Feature Importance ───────────────────────────────────────────────────
    def feature_importance_ciz(self, top_n: int = 20):
        """Logistic Regression veya Random Forest için özellik önem grafiği."""
        model = self.model

        # VotingClassifier içinden LR al
        if hasattr(model, "estimators_"):
            for name, est in zip(["lr", "svc", "nb"],
                                 model.estimators_):
                if hasattr(est, "coef_"):
                    model = est
                    break

        if not hasattr(model, "coef_") and not hasattr(model, "feature_importances_"):
            print("[!]  Bu model için feature importance gösterimi desteklenmiyor.")
            return

        try:
            feature_names = joblib.load(FEATURE_NAMES_PATH)
        except Exception:
            return

        os.makedirs(EVAL_DIR, exist_ok=True)
        label_names = self.sinif_isimleri

        if hasattr(model, "coef_"):
            coef_matrix = model.coef_  # (n_classes, n_features)
            if hasattr(model, "calibrated_classifiers_"):
                return  # CalibratedSVC: coef erişimi zor, atla
        else:
            coef_matrix = model.feature_importances_.reshape(1, -1)
            label_names = ["Global"]

        n_cats = min(len(label_names), coef_matrix.shape[0])
        fig, axes = plt.subplots(2, 5, figsize=(28, 12))
        axes = axes.flatten()

        for i in range(n_cats):
            coefs  = coef_matrix[i]
            top_idx = np.argsort(coefs)[-top_n:][::-1]
            top_feat = [feature_names[j] if j < len(feature_names) else f"f{j}"
                        for j in top_idx]
            top_vals = coefs[top_idx]

            axes[i].barh(range(top_n), top_vals[::-1], color="steelblue", alpha=0.8)
            axes[i].set_yticks(range(top_n))
            axes[i].set_yticklabels(top_feat[::-1], fontsize=7)
            axes[i].set_title(f"{label_names[i]}", fontsize=9, fontweight="bold")
            axes[i].axvline(0, color="black", linewidth=0.5)

        # Boş subplotları kapat
        for j in range(n_cats, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle(f"En Önemli {top_n} Özellik — Kategori Bazlı",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(FEATURE_IMP_PATH, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[OK] Feature importance grafiği kaydedildi -> {FEATURE_IMP_PATH}")

    # ── Sınıf Bazlı F1 Çubuk Grafiği ─────────────────────────────────────────
    def sinif_f1_ciz(self, y_true, y_pred):
        """Her kategori için ayrı F1 skoru gösteren yatay çubuk grafiği.

        Bu grafik hangi kategorilerin iyi, hangilerinin kötü tahmin
        edildiğini tek bakışta gösterir.
        Kısa çubuk = o kategori için model daha az başarılı -> veriye daha
        fazla örnek eklemek veya özellik mühendisliği yapılabilir.
        """
        os.makedirs(EVAL_DIR, exist_ok=True)

        rapor = classification_report(y_true, y_pred,
                                      labels=self.sinif_isimleri,
                                      output_dict=True, zero_division=0)

        kategoriler = self.sinif_isimleri
        f1_skorlar  = [rapor.get(k, {}).get("f1-score", 0) for k in kategoriler]
        renkler     = ["#2196F3" if s >= 0.85 else "#FF9800" if s >= 0.70
                       else "#F44336" for s in f1_skorlar]

        fig, ax = plt.subplots(figsize=(9, 6))
        bars = ax.barh(kategoriler, f1_skorlar, color=renkler, edgecolor="white")

        # Çubukların sağına sayısal değer yaz
        for bar, val in zip(bars, f1_skorlar):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=9, fontweight="bold")

        ax.set_xlim(0, 1.10)
        ax.set_xlabel("F1 Skoru", fontsize=11)
        ax.set_title("Sınıf Bazlı F1 Skorları — Test Seti",
                     fontsize=13, fontweight="bold")
        ax.axvline(0.85, color="green", linestyle="--", alpha=0.6,
                   label="0.85 eşiği")
        ax.legend(fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

        plt.tight_layout()
        kayit = os.path.join(EVAL_DIR, "sinif_f1.png")
        plt.savefig(kayit, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[OK] Sınıf F1 grafiği kaydedildi -> {kayit}")

    # ── Öncelik Modeli Confusion Matrix ──────────────────────────────────────
    def oncelik_cm_ciz(self, oncelik_model, X_test, y_onc_test):
        """Öncelik modelinin (1=Kritik…4=Düşük) confusion matrix'ini çizer.

        Öncelik sınıfları sıralı (ordinal) olduğu için komşu sınıflar
        arasındaki karışma (1↔2, 2↔3) tolere edilebilir,
        uzak sınıflar arasındaki karışma (1↔4) sorunludur.
        """
        if oncelik_model is None:
            print("[!]  Öncelik modeli yok, grafik atlanıyor.")
            return

        os.makedirs(EVAL_DIR, exist_ok=True)
        y_pred = oncelik_model.predict(X_test)

        oncelik_etiketleri = ["Kritik (1)", "Yüksek (2)", "Orta (3)", "Düşük (4)"]
        oncelik_sayisal    = [1, 2, 3, 4]

        cm      = confusion_matrix(y_onc_test, y_pred, labels=oncelik_sayisal)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                    xticklabels=oncelik_etiketleri,
                    yticklabels=oncelik_etiketleri,
                    ax=axes[0], linewidths=0.5)
        axes[0].set_title("Öncelik CM (Sayı)", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Tahmin")
        axes[0].set_ylabel("Gerçek")

        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                    xticklabels=oncelik_etiketleri,
                    yticklabels=oncelik_etiketleri,
                    ax=axes[1], linewidths=0.5)
        axes[1].set_title("Öncelik CM (Normalize)", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Tahmin")
        axes[1].set_ylabel("Gerçek")

        plt.suptitle("BelediyeAI — Öncelik Sınıflandırıcı Performansı",
                     fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()

        kayit = os.path.join(EVAL_DIR, "oncelik_cm.png")
        plt.savefig(kayit, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[OK] Öncelik CM kaydedildi -> {kayit}")

    # ── Metrik Kaydetme ──────────────────────────────────────────────────────
    def metrikleri_kaydet(self, metrikler: dict):
        os.makedirs(EVAL_DIR, exist_ok=True)
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrikler, f, ensure_ascii=False, indent=2)
        print(f"[OK] Metrikler kaydedildi -> {METRICS_PATH}")
