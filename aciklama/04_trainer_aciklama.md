# src/trainer.py — Model Eğitim Modülü

## Dosyanın Amacı

Bu dosya, TF-IDF matrisini alır ve 6 farklı makine öğrenmesi algoritmasını
eğitir. Ardından en yüksek başarıyı gösteren modeli seçer ve diske kaydeder.
Ayrıca öncelik tahmini için ikinci bir model eğitilir.

---

## Eğitilen 6 Model

### 1. Logistic Regression (Lojistik Regresyon)

```python
LogisticRegression(C=5.0, max_iter=1000, solver="saga")
```

**Ne yapar?** Her kategorinin "ağırlıklı toplamı" olarak tahmin yapar.
TF-IDF vektörünün her özelliğine bir ağırlık verir; ağırlıklı toplam
en yüksek olan kategoriyi seçer.

**Avantaj:** Hızlı, yorumlanabilir, feature importance gösterilebilir
**Ne zaman iyi?** Verinin doğrusal ayrılabilir olduğu durumlarda

**Parametreler:**
- `C=5.0`: Regularization gücünün tersi. Yüksek C → az ceza → daha esnek model
- `solver="saga"`: Büyük ve sparse matrisler için optimize edilmiş çözücü

---

### 2. LinearSVC (Destek Vektör Makinesi)

```python
CalibratedClassifierCV(
    LinearSVC(C=1.0, max_iter=3000, class_weight="balanced"),
    cv=3
)
```

**Ne yapar?** Kategorileri birbirinden en geniş "marjla" ayıran
bir sınır (hyperplane) bulur. Metin sınıflandırmada genellikle en iyi
modeller arasındadır.

**Neden CalibratedClassifierCV?**
LinearSVC olasılık değeri üretmez. Dashboard'da "Güven: %87" göstermek
için olasılığa ihtiyaç var. Calibration bu sorunu çözer: SVC'nin ham
skorlarını olasılığa dönüştürür.

**`class_weight="balanced"`:** Az örneği olan kategoriler daha ağır
tartılır. 10 kategori eşit dağıtılmış olsa bile bu parametre iyilik sağlar.

---

### 3. SGD Classifier (Stokastik Gradient Descent)

```python
CalibratedClassifierCV(
    SGDClassifier(
        loss="modified_huber",
        alpha=1e-4,
        max_iter=200,
        class_weight="balanced",
        n_jobs=-1,
    ),
    cv=3
)
```

**Ne yapar?** LinearSVC'ye benzer ama veriyi küçük parçalar (mini-batch)
halinde işler. Büyük veri setlerinde belleği verimli kullanır.

**`loss="modified_huber"`:** Bu kayıp fonksiyonu, olasılık kalibrasyonu
için uygun olan "düzgün" bir gradient sağlar.

**`n_jobs=-1`:** Tüm CPU çekirdeklerini kullan → paralel eğitim.

---

### 4. Complement Naive Bayes

```python
ComplementNB(alpha=0.3)
```

**Ne yapar?** Bayes teoremini kullanır. Kelime olasılıklarından
kategori olasılığını hesaplar.

**"Complement" ne demek?** Normal NB: "Bu kelimeleri gören bir metin
hangi kategoriye ait?" sorusunu sorar. Complement NB: "Bu kelimeleri
görmeyen bir metin hangi kategoriye ait değil?" sorusunu sorar. Bu
yaklaşım, metin sınıflandırmada daha dengeli sonuç verir.

**Türkçe için neden iyi?** Türkçe eklemeli dil yapısında kelime çeşitliliği
çok fazla. NB bu karmaşıklığa rağmen hızlı ve güvenilir tahmin yapar.

**`alpha=0.3`:** Laplace smoothing. Eğitimde görülmemiş kelimelerin
sıfır olasılık vermesini engeller.

---

### 5. Random Forest (Rastgele Orman)

```python
RandomForestClassifier(
    n_estimators=200,    # 200 karar ağacı
    min_samples_split=3,
    class_weight="balanced",
    n_jobs=-1,
)
```

**Ne yapar?** 200 adet karar ağacı eğitir. Her ağaç biraz farklı veri
ve özellikler görür. Final tahmin için tüm ağaçlar "oy" kullanır — çoğunluk
kazanır.

**Örnek bir karar ağacı:**
```
"boru" geçiyor mu?
    ├── Evet → "patlama" veya "sızdırma" geçiyor mu?
    │       ├── Evet → Su-Kanalizasyon
    │       └── Hayır → Altyapı
    └── Hayır → "çöp" geçiyor mu?
            ├── Evet → Temizlik
            └── Hayır → (devam eder...)
```

**200 ağacın ortalaması** → tek ağaçtan çok daha güvenilir

**Dezavantaj:** TF-IDF sparse matrix üzerinde diğer modellere göre yavaş.

---

### 6. Voting Ensemble (Oy Birliği)

```python
VotingClassifier(
    estimators=[("lr", lr), ("svc", svc), ("nb", nb)],
    voting="soft",
    weights=[2, 2, 1],
)
```

**Ne yapar?** Logistic Regression, LinearSVC ve NaiveBayes'in tahminlerini
birleştirir. "Soft voting" modları olasılıkları ortalayarak tahmin yapar.

**Ağırlıklar:** LR ve SVC için 2, NB için 1. Bu, LR ve SVC'nin görüşüne
daha fazla güvenildiğini gösterir.

**Örnek:**
```
Şikayet: "Yol çökmüş"
LR  tahmini: Altyapı (%89), Ulaşım (%07), ...  → ağırlık 2
SVC tahmini: Altyapı (%91), Ulaşım (%05), ...  → ağırlık 2
NB  tahmini: Altyapı (%75), Ulaşım (%15), ...  → ağırlık 1
─────────────────────────────────────────────
Birleşik:  Altyapı (%88)  → SEÇILDI
```

---

## Eğitim Süreci ve Model Seçimi

```
Eğitim Seti (10.800 şikayet)
         │
         ├── Her model için:
         │     1. model.fit(X_train, y_train)   ← eğit
         │     2. model.predict(X_val)           ← doğrulama setinde tahmin
         │     3. f1_score(y_val, y_pred)        ← F1 skoru hesapla
         │     4. cross_val_score(5-fold)        ← 5 katmanlı çapraz doğrulama
         │
         └── En yüksek Val F1 → "en_iyi_model" olarak seçildi
```

### 5-Fold Cross-Validation (5 Katmanlı Çapraz Doğrulama)

```
Eğitim seti 5 eşit parçaya bölünür:

Deneme 1:  [TEST][----][----][----][----]  → F1 hesapla
Deneme 2:  [----][TEST][----][----][----]  → F1 hesapla
Deneme 3:  [----][----][TEST][----][----]  → F1 hesapla
Deneme 4:  [----][----][----][TEST][----]  → F1 hesapla
Deneme 5:  [----][----][----][----][TEST]  → F1 hesapla
                                             Ortalama → CV F1
```

5 farklı denemenin ortalaması, modelin gerçek gücünü tek bir denemeden
çok daha güvenilir biçimde gösterir.

---

## Öncelik Modeli

Kategori modelinden bağımsız olarak **ayrı** bir model eğitilir:

```python
# Girdi:  X_train (aynı TF-IDF matrisi)
# Çıktı:  1, 2, 3 veya 4 (Kritik, Yüksek, Orta, Düşük)

oncelik_modeli = CalibratedClassifierCV(
    LinearSVC(C=0.5, max_iter=2000, class_weight="balanced"),
    cv=3
)
```

Bu model şikayet metnindeki aciliyet kelimelerini öğrenir:
- "patlama", "yangın", "acil" → Kritik (1)
- "uzun süredir", "boru" → Yüksek (2)
- normal şikayetler → Orta (3) veya Düşük (4)

---

## Öğrenme Eğrisi (`ogrenme_egrisi_kaydet`)

```python
train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_train, y_train,
    cv=5,
    train_sizes=np.linspace(0.1, 1.0, 8),  # %10'dan %100'e 8 adım
)
```

Bu grafik iki soruya cevap verir:
1. Model daha fazla veriyle iyi olur mu?
2. Model ezberliyor mu (overfitting)?

```
F1 Skoru
1.0 ─────────────────────────────── Eğitim F1
                                 ╱
0.9 ──────────────────────────╱──── Doğrulama F1
                          ╱
0.8 ──────────────────╱
              ╱
0.7 ──────╱
      ╱
    1000    3000    5000    7000    9000   Örnek Sayısı
```

İdeal: İki çizgi birbirine yaklaşıyor ve stabil oluyor → model iyi genelleştiriyor.

---

## Kaydedilen Dosyalar

```python
models/saved/
├── kategori_siniflandirici.joblib   ← En iyi model
├── oncelik_modeli.joblib            ← Öncelik modeli
└── model_karsilastirma.json         ← Tüm modellerin skorları
```

`model_karsilastirma.json` örnek içeriği:
```json
{
  "en_iyi_model": "LinearSVC",
  "modeller": {
    "Logistic Regression": {"val_accuracy": 0.9234, "val_f1": 0.9230, "cv_f1_mean": 0.9198},
    "LinearSVC":           {"val_accuracy": 0.9412, "val_f1": 0.9409, "cv_f1_mean": 0.9385},
    "SGD Classifier":      {"val_accuracy": 0.9298, "val_f1": 0.9295, "cv_f1_mean": 0.9271},
    "Complement NB":       {"val_accuracy": 0.9156, "val_f1": 0.9148, "cv_f1_mean": 0.9102},
    "Random Forest":       {"val_accuracy": 0.8934, "val_f1": 0.8928, "cv_f1_mean": 0.8897},
    "Voting Ensemble":     {"val_accuracy": 0.9378, "val_f1": 0.9375, "cv_f1_mean": null}
  }
}
```
