# BelediyeAI — Geliştirme Yol Haritası (Roadmap)

Bu döküman, BelediyeAI projesinin mevcut sürümünün üzerine eklenmesi
önerilen özellikleri, modernizasyon adımlarını ve uzun vadeli hedefleri
listeler. Maddeler önem ve uygulama kolaylığı dikkate alınarak
gruplandırılmıştır.

İşaretleme:

- `[ ]` — Henüz başlanmamış
- `[~]` — Devam ediyor / kısmen yapıldı
- `[x]` — Tamamlandı

---

## 1. Kısa Vadeli (1-2 Hafta) — Hızlı Kazanımlar

### 1.1 API Katmanı

- [ ] **FastAPI tabanlı REST endpoint** — `POST /tahmin` ve
      `POST /tahmin/toplu` uç noktaları ile production-ready servis.
- [ ] **Pydantic ile request/response şemaları** — tip güvenliği ve
      otomatik OpenAPI dokümantasyonu.
- [ ] **Docker container** — `Dockerfile` ve `docker-compose.yml`
      ile tek komutla çalıştırma.
- [ ] **Health check endpoint** — `/health` ile orchestration uyumu.

### 1.2 Geliştirici Deneyimi

- [ ] **pytest test suite** — `tests/` dizini, ön işleme ve tahmin için
      birim testleri, %70+ kapsam hedefi.
- [ ] **GitHub Actions CI** — push'larda otomatik test, lint ve pipeline
      çalıştırması (3000 örnekle hızlı).
- [ ] **pre-commit hook'ları** — `black`, `ruff`, `mypy` ile kod kalitesi.
- [ ] **Makefile** — `make install`, `make train`, `make test`,
      `make dashboard` kısayolları.

### 1.3 Loglama ve Hata Yönetimi

- [ ] **Yapılandırılmış loglama** — `logging` modülü ile dosya/konsol
      ayrımı; INFO/DEBUG/ERROR seviyeleri.
- [ ] **Try-except sarmalları** — predictor ve dashboard kritik
      yollarına; kullanıcıya anlamlı hata mesajları.
- [ ] **Uyarı/exception izleme** — Sentry veya benzeri entegrasyon
      (opsiyonel, sadece production için).

---

## 2. Orta Vadeli (1-3 Ay) — Model ve Veri İyileştirme

### 2.1 Modern NLP Modelleri

- [ ] **BERTurk / mBERT fine-tuning** — TF-IDF + Linear SVC üzerine
      Turkish BERT modeli ile transfer learning; F1 skorunda %5-8
      iyileşme beklenir.
- [ ] **Sentence Transformers** — `paraphrase-multilingual-MiniLM`
      ile cümle gömme; benzer şikayet bulma için cosine similarity
      yerine semantic search.
- [ ] **DistilBERT inference optimizasyonu** — ONNX runtime ile
      çıkarım hızlandırma (CPU'da 3-5x hız).
- [ ] **Çok etiketli sınıflandırma** — Bir şikayet birden fazla
      kategoriye girebilir (örnek: Çevre + Zabıta).

### 2.2 Veri Genişletmesi

- [ ] **Gerçek veri toplama protokolü** — anonimleştirilmiş gerçek
      belediye şikayetleri ile fine-tune; veri etiketleme rehberi.
- [ ] **Active learning döngüsü** — model güveni düşük örnekler
      manuel etiketlenir, modele geri beslenir.
- [ ] **Veri arttırma (augmentation)** — Türkçe için back-translation
      (TR -> EN -> TR), eş anlamlı kelime değişimi.
- [ ] **İlçe bazlı dengeli örnekleme** — küçük ilçeler için sentetik
      veri arttırılır; bölgesel önyargı azaltılır.

### 2.3 Aktif Öğrenme ve Geri Bildirim

- [ ] **Dashboard'a "Yanlış mı?" butonu** — kullanıcının tahmini
      düzeltebileceği ara yüz; düzeltmeler `feedback.csv`'ye yazılır.
- [ ] **Periyodik retraining** — haftalık cron job ile yeni
      geri bildirimle modeli güncelleme.
- [ ] **Model versiyonlama** — MLflow veya basit semver ile model
      sürüm takibi; canary deployment desteği.

---

## 3. Uzun Vadeli (3-6 Ay) — Production ve Ölçeklendirme

### 3.1 Yüksek Hacimli Servis

- [ ] **Redis önbellekleme** — sık görülen şikayet metinleri için
      tahmin cache'i (TTL 24 saat).
- [ ] **Kuyruk tabanlı işleme** — Celery + RabbitMQ ile toplu
      şikayet işleme; senkron API yerine async.
- [ ] **Yatay ölçekleme** — Kubernetes manifest dosyaları, HPA
      konfigürasyonu.
- [ ] **PostgreSQL entegrasyonu** — CSV yerine veritabanı; şikayet,
      kullanıcı, geri bildirim tabloları.

### 3.2 Gelişmiş Analitik

- [ ] **Anomali tespiti** — bir mahallede aynı kategoriden ani şikayet
      artışı (örnek: 1 saatte 50 "patlama") otomatik alarm üretir.
- [ ] **Trend tahmini** — Prophet veya LSTM ile gelecek 30 günlük
      kategori bazında şikayet sayısı tahmini.
- [ ] **Heatmap** — Folium ile ilçe/mahalle bazlı interaktif harita;
      açık veri (Ankara nokta verisi) ile entegre.
- [ ] **Otomatik özet** — günlük/haftalık bülten; en yoğun kategori,
      kritik şikayet sayısı, çözüm oranı.

### 3.3 Vatandaş Arayüzü

- [ ] **Mobil-uyumlu vatandaş portalı** — şikayet bildirme + durum
      sorgulama; SMS doğrulama.
- [ ] **WhatsApp Business entegrasyonu** — bot ile şikayet kabul;
      ChatGPT-like akıllı diyalog.
- [ ] **Sesli şikayet desteği** — Whisper modeli ile ses-metin
      dönüşümü, ardından sınıflandırma.
- [ ] **Çok dilli destek** — Kürtçe, Arapça (Suriyeli vatandaşlar
      için) şikayet kabulü.

---

## 4. Güvenlik ve Uyumluluk

- [ ] **KVKK uyumluluğu** — kişisel veri tespiti (TC kimlik, telefon,
      adres) ve maskeleme; veri saklama politikaları.
- [ ] **Rol bazlı erişim kontrolü (RBAC)** — dashboard'a giriş
      yetkilendirmesi; rol bazlı sayfa görünürlüğü.
- [ ] **Audit log** — kim, ne zaman, hangi şikayeti gördü/değiştirdi.
- [ ] **Penetrasyon testi** — OWASP Top 10 kontrolü, özellikle
      injection ve XSS.
- [ ] **HTTPS zorunlu** — Let's Encrypt sertifikası, HSTS header.

---

## 5. Dokümantasyon ve Topluluk

- [ ] **Sphinx tabanlı API dokümantasyonu** — `docs/` dizini,
      otomatik docstring çıkarımı, ReadTheDocs hosting.
- [ ] **Mimari kararlar kaydı (ADR)** — `docs/adr/` altında önemli
      kararların gerekçesi.
- [ ] **Katkı sağlama rehberi** — `CONTRIBUTING.md`; PR şablonu,
      issue şablonu, davranış kuralları.
- [ ] **Video tutorial** — YouTube/Vimeo'da pipeline'ın çalıştırılması
      ve dashboard kullanımı; 10-15 dakikalık tanıtım.
- [ ] **Vaka çalışması** — bir ilçenin gerçek şikayet verisiyle
      uygulanmış örnek (anonimleştirilmiş).

---

## 6. Yenilikçi Fikirler (Araştırma)

- [ ] **LLM tabanlı öncelik açıklayıcı** — Tahmin edilen önceliğin
      neden o olduğunu doğal dilde açıklayan modül (örnek: "Bu şikayet
      'patlama' anahtar kelimesini içerdiği için Kritik olarak
      sınıflandırıldı").
- [ ] **Departman iş yükü optimizasyonu** — operasyonel araştırma ile
      şikayet atama; departmanların aynı anda işleyebileceği
      şikayet sayısı dikkate alınır.
- [ ] **Vatandaş memnuniyet skoru tahmini** — kapanış metnindeki
      duygu analizi ile çözüm kalitesi değerlendirmesi.
- [ ] **Konuşma tonu sınıflandırması** — `sinirli`, `umitsiz`,
      `samimi` gibi tonların ayrı bir model ile tespiti; öncelikle
      etkileşim.
- [ ] **Belediye-içi sosyal ağ analizi** — hangi şikayetlerin hangi
      departmanlar arası transfere yol açtığını analiz; iş akışı
      iyileştirme.

---

## 7. Teknik Borç ve Bakım

- [ ] **scikit-learn sürüm yükseltmesi** — pickle uyumluluğu
      modellerini 1.8+ ile yeniden eğitilmesi.
- [ ] **Type hint kapsamı** — `mypy --strict` ile %90+ tip kapsamı.
- [ ] **Test verisi izolasyonu** — pipeline'da `RAW_DATA_PATH` üretimi
      ile test seti tamamen ayrıştırılmalı (data leakage önleme).
- [ ] **Bellek profili** — büyük veri setlerinde (>100K) RAM
      kullanımı; sparse matrix optimizasyonu.
- [ ] **Konfigürasyon dosyası** — `config.py` yerine `pyproject.toml`
      veya `config.yaml`; ortam bazlı override.

---

## Önceliklendirme Matrisi

| Özellik                             | Etki    | Çaba    | Öncelik   |
| ----------------------------------- | ------- | ------- | --------- |
| FastAPI REST endpoint               | Yüksek  | Düşük   | Hemen     |
| Docker container                    | Yüksek  | Düşük   | Hemen     |
| pytest test suite                   | Yüksek  | Orta    | Kısa vade |
| GitHub Actions CI                   | Orta    | Düşük   | Hemen     |
| BERTurk fine-tuning                 | Yüksek  | Yüksek  | Orta vade |
| Dashboard geri bildirim butonu      | Yüksek  | Orta    | Kısa vade |
| Anomali tespiti                     | Yüksek  | Yüksek  | Orta vade |
| Redis cache                         | Orta    | Düşük   | Orta vade |
| KVKK uyumluluk                      | Yüksek  | Yüksek  | Production öncesi |
| Mobil vatandaş portalı              | Yüksek  | Çok yüksek | Uzun vade |

---

## Katkıda Bulunmak İster Misiniz?

Bu listedeki herhangi bir maddeyi seçip pull request açabilirsiniz.
Daha önce yapılmamış bir madde için bir issue oluşturup tartışmaya
başlamanız da memnuniyetle karşılanır.

Yeni öneriler için issue açarken aşağıdaki bilgileri eklemeniz tartışmayı kolaylaştırır:

1. Hangi soruna/ihtiyaca cevap veriyor?
2. Mevcut özelliklerle nasıl entegre olur?
3. Tahmini çaba (saat/gün cinsinden)?
4. Test edilebilirliği nasıl olur?
