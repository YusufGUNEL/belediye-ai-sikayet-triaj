# -*- coding: utf-8 -*-
"""
BelediyeAI — Smoke Testleri
────────────────────────────
Projenin temel parçalarının bozulmadan çalıştığını doğrular:
  1. Ön işleme (metin temizleme) doğru çalışıyor mu
  2. config.py bütünlüğü (kategori/öncelik tanımları tutarlı mı)
  3. Eğitilmiş model uçtan uca tahmin yapabiliyor mu (model varsa)

Çalıştırma:
    python -m pytest -v
"""

import os
import sys

import pytest

# Proje kökünü yola ekle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from src.preprocessor import metin_temizle, tr_lowercase


# ─── 1. ÖN İŞLEME ─────────────────────────────────────────────────────────────

def test_tr_lowercase_dogru():
    # Türkçe'ye özgü dönüşümler: I→ı, İ→i, Ç→ç
    assert tr_lowercase("ISTANBUL") == "ıstanbul"
    assert tr_lowercase("İZMİR") == "izmir"
    assert tr_lowercase("ÇANKAYA") == "çankaya"


def test_metin_temizle_non_str_guvenli():
    # Sayı / None gibi metin olmayan girdiler boş string döndürür, çökmez
    assert metin_temizle(None) == ""
    assert metin_temizle(12345) == ""


@pytest.mark.parametrize("girdi", ["", "   ", "!!!", "??", ".", "a", "😀😀", "<br><p>"])
def test_metin_temizle_kenar_durumlar_cokmez(girdi):
    # Bozuk / boş girdilerde istisna fırlatmamalı; her zaman str dönmeli
    sonuc = metin_temizle(girdi)
    assert isinstance(sonuc, str)


def test_metin_temizle_html_ve_sayi():
    temiz = metin_temizle("<p>3 gündür çöp toplanmıyor!!!</p>")
    # HTML etiketi kalmamalı
    assert "<" not in temiz and ">" not in temiz
    # Rakamlar 'sayi' token'ına dönmeli (rakam kalmamalı)
    assert not any(ch.isdigit() for ch in temiz)


def test_metin_temizle_kucuk_harf():
    temiz = metin_temizle("ÇÖPLER TOPLANMIYOR")
    assert temiz == temiz.lower() or "çöpler" in temiz


# ─── 2. CONFIG BÜTÜNLÜĞÜ ──────────────────────────────────────────────────────

def test_kategoriler_yapisi():
    assert len(config.KATEGORILER) == 10
    for ad, bilgi in config.KATEGORILER.items():
        assert "departman" in bilgi
        assert "alt_kategoriler" in bilgi and len(bilgi["alt_kategoriler"]) > 0
        assert bilgi["base_oncelik"] in (1, 2, 3, 4)


def test_oncelik_seviyeleri():
    assert set(config.ONCELIK_SEVIYELERI.keys()) == {1, 2, 3, 4}
    for sv in config.ONCELIK_SEVIYELERI.values():
        assert "ad" in sv and "renk" in sv
        assert sv["renk"].startswith("#")


def test_ilce_agirliklari_pozitif():
    assert len(config.ILCELER) > 0
    assert all(w > 0 for w in config.ILCELER.values())


def test_durum_agirliklari_tutarli():
    # Her durum için bir ağırlık olmalı ve toplam ~1
    assert len(config.DURUMLAR) == len(config.DURUM_AGIRLIKLARI)
    assert abs(sum(config.DURUM_AGIRLIKLARI) - 1.0) < 1e-6


# ─── 3. UÇTAN UCA TAHMİN (model varsa) ────────────────────────────────────────

model_yok = not os.path.exists(config.CLASSIFIER_PATH)


@pytest.mark.skipif(model_yok, reason="Eğitilmiş model yok; önce run_pipeline.py çalıştırın")
def test_tahmin_uctan_uca():
    from src.predictor import SikayetTahminleyici
    t = SikayetTahminleyici()
    sonuc = t.tahmin_et("Çankaya'da su borusu patladı, sular yola fışkırıyor")

    # Beklenen alanlar mevcut ve geçerli
    assert sonuc["kategori"] in config.KATEGORILER
    assert sonuc["departman"] == config.KATEGORILER[sonuc["kategori"]]["departman"]
    assert sonuc["oncelik"] in (1, 2, 3, 4)
    assert sonuc["oncelik_adi"] == config.ONCELIK_SEVIYELERI[sonuc["oncelik"]]["ad"]
    if sonuc["guven"] is not None:
        assert 0.0 <= sonuc["guven"] <= 1.0


@pytest.mark.skipif(model_yok, reason="Eğitilmiş model yok; önce run_pipeline.py çalıştırın")
def test_su_borusu_su_kategorisine_gider():
    # Net bir su şikayeti doğru kategoriye gitmeli (model mantık kontrolü)
    from src.predictor import SikayetTahminleyici
    t = SikayetTahminleyici()
    sonuc = t.tahmin_et("Mahallede içme suyu 3 gündür akmıyor, su kesintisi var")
    assert sonuc["kategori"] == "Su-Kanalizasyon"
