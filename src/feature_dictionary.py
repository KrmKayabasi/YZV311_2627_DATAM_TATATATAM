"""Generate reports/feature_dictionary.md for the current accepted feature set.

    python -m src.feature_dictionary

For every column: name, family, sub-group, short Turkish description, source table(s), meaning of
NaN, and the rank / share of LightGBM gain averaged over the 3 seeds of the reference experiment.
Rejected families get one paragraph each with the reason for rejection.
"""
from __future__ import annotations

import json
import re

import numpy as np

from src.features import build
from src.io import ROOT
from src.phase3 import rep, state

T = {"buy": "satın alma", "add": "sepete ekleme", "remove": "sepetten çıkarma", "search": "arama", "visit": "sayfa ziyareti"}
TB = {"buy": "product_buy", "add": "add_to_cart", "remove": "remove_from_cart", "search": "search_query", "visit": "page_visit"}
NA_NONE = "yok (sayım; olay yoksa 0)"


def describe(c: str) -> tuple[str, str, str, str]:
    """-> (sub-group, description, source tables, NaN meaning)"""
    # ---------------- base
    m = re.fullmatch(r"(buy|add|remove|search)_n(_dd)?(?:_w(\d+))?", c)
    if m:
        t, dd, w = m.groups()
        per = f"son {w} günde" if w else "tüm dönemde (140 gün)"
        return ("base: sayımlar", f"{per} {T[t]} satır sayısı{' (aynı gün tekrarları silinmiş)' if dd else ' (ham)'}",
                TB[t] + (" (tekil)" if dd else ""), NA_NONE)
    m = re.fullmatch(r"visit_n(?:_w(\d+))?", c)
    if m:
        w = m.group(1)
        return ("base: sayımlar", f"{'son ' + w + ' günde' if w else 'tüm dönemde'} toplam sayfa görüntüleme (page_visit_count toplamı)",
                "page_visit", NA_NONE)
    m = re.fullmatch(r"(buy|add|remove|search|visit)_(days|rec|first)", c)
    if m:
        t, k = m.groups()
        d = {"days": (f"{T[t]} yapılan farklı gün sayısı", NA_NONE),
             "rec": (f"son {T[t]} olayından cutoff'a kadar geçen gün (1 = 2022-11-09)", f"kullanıcının hiç {T[t]} olayı yok"),
             "first": (f"ilk {T[t]} olayından cutoff'a kadar geçen gün", f"kullanıcının hiç {T[t]} olayı yok")}[k]
        return ("base: recency/frekans", d[0], TB[t], d[1])
    base_special = {
        "visit_rows": ("base: sayımlar", "(gün, URL) ziyaret satırı sayısı", "page_visit", NA_NONE),
        "visit_urls": ("base: sayımlar", "ziyaret edilen farklı URL sayısı", "page_visit", NA_NONE),
        "buy_skus": ("base: sayımlar", "satın alınan farklı ürün sayısı", "product_buy", NA_NONE),
        "buy_price_mean": ("base: fiyat", "satın alınan ürünlerin ortalama fiyat bucket'ı (0–99)", "product_buy + product_properties", "hiç satın alma yok"),
        "any_rec": ("base: genel aktivite", "herhangi bir olaydan bu yana geçen gün", "tüm event tabloları", "yok (her kullanıcının en az bir olayı var)"),
        "any_first": ("base: genel aktivite", "ilk olaydan bu yana geçen gün (kıdem)", "tüm event tabloları", "yok"),
        "act_days": ("base: genel aktivite", "herhangi bir olay olan farklı gün sayısı", "tüm event tabloları", NA_NONE),
        "any_n_w7": ("base: genel aktivite", "son 7 gündeki toplam olay satırı", "tüm event tabloları", NA_NONE),
        "has_purchase_history": ("base: segment", "geçmişte en az bir satın alma var mı (0/1)", "product_buy", "yok"),
    }
    if c in base_special:
        return base_special[c]
    # ---------------- visit family
    m = re.fullmatch(r"visit_(cnt|days|urls)_w(\d+)", c)
    if m:
        k, w = m.groups()
        d = {"cnt": "toplam sayfa görüntüleme", "days": "ziyaret yapılan gün sayısı", "urls": "farklı URL sayısı"}[k]
        return ("visit: pencereler", f"son {w} günde {d}", "page_visit", NA_NONE)
    m = re.fullmatch(r"visit_mom_(\d+)v(\d+)", c)
    if m:
        a, b = m.groups()
        return ("visit: momentum", f"son {a} gündeki günlük ziyaret hızı / önceki {b} günün günlük hızı (yumuşatılmış oran)", "page_visit", "yok")
    visit_special = {
        "visit_cnt_per_day": ("visit: yoğunluk", "aktif ziyaret günü başına ortalama sayfa görüntüleme", "page_visit", "hiç ziyaret yok"),
        "visit_cnt_max_day": ("visit: yoğunluk", "tek günde en yüksek sayfa görüntüleme", "page_visit", "hiç ziyaret yok"),
        "visit_urls_per_day": ("visit: yoğunluk", "aktif gün başına ortalama farklı URL", "page_visit", "hiç ziyaret yok"),
        "visit_cnt_last_day": ("visit: yoğunluk", "son ziyaret günündeki sayfa görüntüleme", "page_visit", "hiç ziyaret yok"),
        "visit_rec2": ("visit: boşluklar", "sondan ikinci ziyaret gününden bu yana geçen gün", "page_visit", "2'den az ziyaret günü"),
        "visit_overdue_med": ("visit: boşluklar", "son ziyaretten bu yana geçen gün / ziyaret günleri arası medyan boşluk", "page_visit", "2'den az ziyaret günü"),
        "visit_overdue_mean": ("visit: boşluklar", "son ziyaretten bu yana geçen gün / ortalama boşluk", "page_visit", "2'den az ziyaret günü"),
        "visit_rec_minus_gap": ("visit: boşluklar", "son ziyaretten bu yana geçen gün − medyan boşluk", "page_visit", "2'den az ziyaret günü"),
        "visit_url_lpop_mean": ("visit: URL LOO istatistikleri", "ziyaret edilen URL'lerin ortalama log(1+popülerlik); popülerlik = URL'yi ziyaret eden DİĞER kullanıcı sayısı", "page_visit", "hiç ziyaret yok"),
        "visit_url_lpop_mean_w7": ("visit: URL LOO istatistikleri", "son 7 günde ziyaret edilen URL'lerin ortalama log popülerliği", "page_visit", "son 7 günde ziyaret yok"),
        "visit_url_personal_share": ("visit: URL LOO istatistikleri", "başka hiç kimsenin ziyaret etmediği URL'lerin payı", "page_visit", "hiç ziyaret yok"),
        "visit_url_popular_share": ("visit: URL LOO istatistikleri", "≥ 1000 başka kullanıcının ziyaret ettiği URL'lerin payı", "page_visit", "hiç ziyaret yok"),
        "visit_url_buyday_max": ("visit: URL LOO istatistikleri", "ziyaret edilen URL'ler arasında en yüksek 'aynı gün alım oranı' (diğer kullanıcıların o URL'yi ziyaret ettiği günlerin aynı gün alım yapılan payı; m=20 ile yumuşatılmış)", "page_visit + product_buy (tekil)", "hiç ziyaret yok"),
        "visit_url_buyday_mean": ("visit: URL LOO istatistikleri", "ziyaret edilen URL'lerin ortalama aynı gün alım oranı", "page_visit + product_buy (tekil)", "hiç ziyaret yok"),
        "visit_url_buyday_wmean": ("visit: URL LOO istatistikleri", "sayfa görüntülemeyle ağırlıklı ortalama aynı gün alım oranı", "page_visit + product_buy (tekil)", "hiç ziyaret yok"),
        "visit_url_buyday_max_w7": ("visit: URL LOO istatistikleri", "son 7 günde ziyaret edilen URL'ler arasında en yüksek aynı gün alım oranı", "page_visit + product_buy (tekil)", "son 7 günde ziyaret yok"),
        "visit_url_buyday_mean_w7": ("visit: URL LOO istatistikleri", "son 7 günde ziyaret edilen URL'lerin ortalama aynı gün alım oranı", "page_visit + product_buy (tekil)", "son 7 günde ziyaret yok"),
        "visit_url_buyday_max_w28": ("visit: URL LOO istatistikleri", "son 28 günde ziyaret edilen URL'ler arasında en yüksek aynı gün alım oranı", "page_visit + product_buy (tekil)", "son 28 günde ziyaret yok"),
        "visit_url_addday_max": ("visit: URL LOO istatistikleri", "ziyaret edilen URL'ler arasında en yüksek 'aynı gün sepete ekleme oranı' (LOO, yumuşatılmış)", "page_visit + add_to_cart (tekil)", "hiç ziyaret yok"),
        "visit_url_addday_mean": ("visit: URL LOO istatistikleri", "ziyaret edilen URL'lerin ortalama aynı gün sepete ekleme oranı", "page_visit + add_to_cart (tekil)", "hiç ziyaret yok"),
        "visit_url_addday_max_w7": ("visit: URL LOO istatistikleri", "son 7 günde ziyaret edilen URL'ler arasında en yüksek aynı gün sepete ekleme oranı", "page_visit + add_to_cart (tekil)", "son 7 günde ziyaret yok"),
        "visit_url_hi_buyday_rec": ("visit: URL LOO istatistikleri", "aynı gün alım oranı ≥ 0.5 olan bir URL'nin son ziyaretinden bu yana geçen gün ('yüksek niyetli sayfa' recency'si)", "page_visit + product_buy (tekil)", "böyle bir URL hiç ziyaret edilmedi"),
        "visit_url_hi_addday_rec": ("visit: URL LOO istatistikleri", "aynı gün sepete ekleme oranı ≥ 0.5 olan bir URL'nin son ziyaretinden bu yana geçen gün", "page_visit + add_to_cart (tekil)", "böyle bir URL hiç ziyaret edilmedi"),
    }
    if c in visit_special:
        return visit_special[c]
    m = re.fullmatch(r"visit_gap_(mean|med|std|min|max|last|cv)", c)
    if m:
        k = {"mean": "ortalaması", "med": "medyanı", "std": "standart sapması", "min": "en küçüğü", "max": "en büyüğü",
             "last": "son değeri (son iki ziyaret günü arası)", "cv": "değişim katsayısı (std/ortalama)"}[m.group(1)]
        return ("visit: boşluklar", f"ziyaret günleri arası boşlukların (gün) {k}", "page_visit", "2'den az ziyaret günü")
    # ---------------- prod family
    m = re.fullmatch(r"p_svd(\d+)", c)
    if m:
        return ("prod: kategori SVD", f"kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) {int(m.group(1)) + 1}. SVD bileşeni (12 bileşen)",
                "product_buy, add_to_cart, remove_from_cart (tekil) + product_properties", "hiç alım/sepet/çıkarma yok")
    prod = {
        "p_cats": ("prod: çeşitlilik", "etkileşilen (alım/sepet/çıkarma) farklı kategori sayısı", NA_NONE),
        "p_cat_entropy": ("prod: çeşitlilik", "etkileşimlerin kategori dağılımının entropisi", "hiç alım/sepet/çıkarma yok"),
        "p_top_cat_share": ("prod: çeşitlilik", "en sık kategorinin etkileşim payı", "hiç alım/sepet/çıkarma yok"),
        "p_cat_overdue_min": ("prod: kategori tekrar döngüsü", "kullanıcının aldığı kategoriler arasında min(kategoride son alımdan bu yana gün / kategorinin LOO tekrar alım döngüsü)", "hiç alım yok"),
        "p_cat_overdue_closest1": ("prod: kategori tekrar döngüsü", "bu oranın 1'e (döngünün dolduğu ana) en yakın değeri |oran − 1|", "hiç alım yok"),
        "p_fast_cat_share": ("prod: kategori tekrar döngüsü", "alım günlerinin, döngüsü ≤ 21 gün olan (hızlı tekrar edilen) kategorilerdeki payı", "hiç alım yok"),
        "p_cat_repeat_rate_mean": ("prod: kategori tekrar döngüsü", "alınan kategorilerin ortalama LOO tekrar alım oranı (kategoriyi alan DİĞER kullanıcıların ≥2 günde alma payı)", "hiç alım yok"),
        "p_cat_repeat_rate_max": ("prod: kategori tekrar döngüsü", "alınan kategorilerin en yüksek LOO tekrar alım oranı", "hiç alım yok"),
        "p_cat_cycle_min": ("prod: kategori tekrar döngüsü", "alınan kategorilerin en kısa LOO tekrar alım döngüsü (gün)", "hiç alım yok"),
        "p_main_cat_cycle": ("prod: kategori tekrar döngüsü", "ana kategorinin (en çok alım günü olan) LOO tekrar döngüsü", "hiç alım yok"),
        "p_main_cat_overdue": ("prod: kategori tekrar döngüsü", "ana kategoride son alımdan bu yana gün / döngü", "hiç alım yok"),
        "p_main_cat_repeat_rate": ("prod: kategori tekrar döngüsü", "ana kategorinin LOO tekrar alım oranı", "hiç alım yok"),
        "p_sku_lpop_mean": ("prod: popülerlik/trend", "alınan/sepete eklenen ürünlerin ortalama log LOO popülerliği", "hiç alım/sepet yok"),
        "p_sku_personal_share": ("prod: popülerlik/trend", "başka kimsenin almadığı/eklemediği ürünlerin payı", "hiç alım/sepet yok"),
        "p_sku_trend_mean_w14": ("prod: popülerlik/trend", "son 14 günde etkileşilen ürünlerin ortalama trendi (son 7 gün / önceki 28 günün haftalık ortalaması, LOO)", "son 14 günde alım/sepet yok"),
        "p_sku_trend_max_w14": ("prod: popülerlik/trend", "aynı trendin en büyüğü", "son 14 günde alım/sepet yok"),
        "p_cat_trend_mean_w14": ("prod: popülerlik/trend", "son 14 günde etkileşilen kategorilerin ortalama trendi (LOO)", "son 14 günde alım/sepet yok"),
        "p_name_ham_mean_last5": ("prod: ad kodu benzerliği", "son 5 farklı ürünün ad kodları (PQ) arasındaki ortalama Hamming benzerliği (eşit pozisyon sayısı, 0–16)", "2'den az farklı ürün"),
        "p_name_ham_max_last5": ("prod: ad kodu benzerliği", "aynı çiftler arasında en yüksek Hamming benzerliği", "2'den az farklı ürün"),
    }
    if c in prod:
        g, d, na = prod[c]
        return (g, d, "product_buy / add_to_cart / remove_from_cart (tekil) + product_properties", na)
    # ---------------- search family (raw)
    m = re.fullmatch(r"s_n_w(\d+)", c)
    if m:
        return ("search: pencereler", f"son {m.group(1)} günde arama satırı sayısı (ham)", "search_query", NA_NONE)
    m = re.fullmatch(r"s_nd_n_w(\d+)", c)
    if m:
        return ("search: pencereler", f"son {m.group(1)} günde varsayılan olmayan sorgu sayısı", "search_query", NA_NONE)
    m = re.fullmatch(r"s_nd_distinct_w(\d+)", c)
    if m:
        return ("search: pencereler", f"son {m.group(1)} günde farklı (varsayılan olmayan) sorgu kodu sayısı", "search_query", NA_NONE)
    m = re.fullmatch(r"s_days_w(\d+)", c)
    if m:
        return ("search: pencereler", f"son {m.group(1)} günde arama yapılan gün sayısı", "search_query", NA_NONE)
    srch = {
        "s_default_n": ("search: varsayılan sorgu", "varsayılan/boş sorgu kodunun (tüm aramaların ~%30'u) kullanım sayısı", NA_NONE),
        "s_default_share": ("search: varsayılan sorgu", "aramalar içinde varsayılan sorgunun payı", "hiç arama yok"),
        "s_nd_rec": ("search: varsayılan sorgu", "son varsayılan olmayan aramadan bu yana gün", "varsayılan olmayan arama yok"),
        "s_default_rec": ("search: varsayılan sorgu", "son varsayılan aramadan bu yana gün", "varsayılan arama yok"),
        "s_nd_first": ("search: varsayılan sorgu", "ilk varsayılan olmayan aramadan bu yana gün", "varsayılan olmayan arama yok"),
        "s_nd_diversity": ("search: tekrar/çeşitlilik", "farklı sorgu kodu / varsayılan olmayan arama sayısı", "varsayılan olmayan arama yok"),
        "s_requery_share": ("search: tekrar/çeşitlilik", "birden fazla günde tekrar edilen sorguların payı", "varsayılan olmayan arama yok"),
        "s_max_repeat": ("search: tekrar/çeşitlilik", "aynı sorgu kodunun en çok tekrar sayısı", "varsayılan olmayan arama yok"),
        "s_q_lpop_mean": ("search: sorgu LOO istatistikleri", "sorgu kodlarının ortalama log LOO popülerliği (aynı kodu arayan DİĞER kullanıcı sayısı)", "varsayılan olmayan arama yok"),
        "s_q_personal_share": ("search: sorgu LOO istatistikleri", "başka kimsenin aramadığı kodların payı", "varsayılan olmayan arama yok"),
        "s_q_lpop_last": ("search: sorgu LOO istatistikleri", "son sorgu kodunun log LOO popülerliği", "varsayılan olmayan arama yok"),
        "s_q_buyday_max": ("search: sorgu LOO istatistikleri", "sorgu kodları arasında en yüksek aynı gün alım oranı (LOO, yumuşatılmış)", "varsayılan olmayan arama yok"),
        "s_q_buyday_mean": ("search: sorgu LOO istatistikleri", "sorgu kodlarının ortalama aynı gün alım oranı", "varsayılan olmayan arama yok"),
        "s_q_buyday_max_w7": ("search: sorgu LOO istatistikleri", "son 7 gündeki sorgular arasında en yüksek aynı gün alım oranı", "son 7 günde arama yok"),
        "s_q_addday_max": ("search: sorgu LOO istatistikleri", "sorgu kodları arasında en yüksek aynı gün sepete ekleme oranı", "varsayılan olmayan arama yok"),
        "s_q_addday_mean": ("search: sorgu LOO istatistikleri", "ortalama aynı gün sepete ekleme oranı", "varsayılan olmayan arama yok"),
        "s_q_addday_max_w7": ("search: sorgu LOO istatistikleri", "son 7 gündeki sorgular arasında en yüksek aynı gün sepete ekleme oranı", "son 7 günde arama yok"),
        "s_ham_mean_last5": ("search: Hamming tutarlılığı", "son 5 farklı sorgu kodu arasındaki ortalama Hamming benzerliği (0–16)", "2'den az farklı sorgu"),
        "s_ham_max_last5": ("search: Hamming tutarlılığı", "aynı çiftler arasında en yüksek Hamming benzerliği", "2'den az farklı sorgu"),
        "s_ham_last2": ("search: Hamming tutarlılığı", "son iki farklı sorgu arasındaki Hamming benzerliği", "2'den az farklı sorgu"),
    }
    if c in srch:
        g, d, na = srch[c]
        src = "search_query + query_vectors" + (" + product_buy/add_to_cart (tekil)" if "buyday" in c or "addday" in c else "")
        return (g, d, src, na)
    # ---------------- act family (dd variant: same-day repeats removed from buy/add/remove/search)
    ACT_SRC = "tüm event tabloları (buy/add/remove/search tekil)"
    ACT_NA = "kullanıcının hiç olayı yok"
    m = re.fullmatch(r"act_(days|ev)_w(\d+)", c)
    if m:
        k, w = m.groups()
        d = (f"son {w} günde herhangi bir olay olan farklı gün sayısı" if k == "days"
             else f"son {w} günde toplam olay sayısı (ziyaret: page_visit_count)")
        return ("act: pencereler", d, ACT_SRC, NA_NONE)
    m = re.fullmatch(r"act_mom_(days_)?(\d+)v(\d+)", c)
    if m:
        dd_, a, b = m.groups()
        what = "aktif gün" if dd_ else "olay"
        return ("act: momentum", f"son {a} gündeki günlük {what} hızı / hemen önceki {b} günün günlük hızı (yumuşatılmış oran)",
                ACT_SRC, ACT_NA)
    m = re.fullmatch(r"act_gap_(mean|med|std|min|max|last|cv)", c)
    if m:
        k = {"mean": "ortalaması", "med": "medyanı", "std": "standart sapması", "min": "en küçüğü", "max": "en büyüğü",
             "last": "en son değeri", "cv": "değişim katsayısı (std / ortalama)"}[m.group(1)]
        return ("act: boşluklar", f"ardışık aktif günler arası boşlukların {k}", ACT_SRC, "2'den az aktif gün")
    m = re.fullmatch(r"act_mix_(buy|add|remove|search|visit)(_w28)?", c)
    if m:
        t, w = m.groups()
        return ("act: olay karışımı", f"{'son 28 gündeki' if w else 'tüm'} olayların içinde {T[t]} payı", ACT_SRC,
                "ilgili dönemde hiç olay yok")
    m = re.fullmatch(r"act_dec(\d+)_(buy|add|remove|search|visit)", c)
    if m:
        h, t = m.groups()
        return ("act: sönümlenen sayımlar", f"{T[t]} olaylarının yarı ömrü {h} gün olan üstel ağırlıklı toplamı (dün = 1)",
                ACT_SRC, f"kullanıcının hiç olayı yok (hiç {T[t]} olayı olmayan aktif kullanıcıda 0)")
    act_special = {
        "act_weekend_share": ("act: haftanın günü", "aktif günlerin hafta sonuna (Cmt/Paz) düşen payı", ACT_SRC, ACT_NA),
        "act_sunday_share": ("act: haftanın günü", "aktif günlerin pazara düşen payı", ACT_SRC, ACT_NA),
        "act_ev_per_day": ("act: yoğunluk", "aktif gün başına olay sayısı", ACT_SRC, ACT_NA),
        "act_day_density": ("act: yoğunluk", "aktif gün sayısı / ilk olaydan bu yana geçen gün", ACT_SRC, ACT_NA),
        "act_streak_cur": ("act: seriler", "en son ardışık aktif gün serisinin uzunluğu", ACT_SRC, ACT_NA),
        "act_streak_max": ("act: seriler", "en uzun ardışık aktif gün serisi", ACT_SRC, ACT_NA),
        "act_active_last_day": ("act: seriler", "2022-11-09'da aktif mi (0/1)", ACT_SRC, ACT_NA),
        "act_rec2": ("act: boşluklar", "sondan ikinci aktif günden cutoff'a kadar geçen gün", ACT_SRC, "2'den az aktif gün"),
        "act_overdue_med": ("act: boşluklar", "son aktif günden bu yana geçen gün / medyan boşluk (gecikme oranı)", ACT_SRC, "2'den az aktif gün"),
        "act_overdue_mean": ("act: boşluklar", "son aktif günden bu yana geçen gün / ortalama boşluk", ACT_SRC, "2'den az aktif gün"),
        "act_rec_minus_gap": ("act: boşluklar", "son aktif günden bu yana geçen gün − medyan boşluk", ACT_SRC, "2'den az aktif gün"),
        "act_breadth": ("act: genişlik", "kullanılan farklı olay türü sayısı (1–5)", ACT_SRC, ACT_NA),
        "act_breadth_w7": ("act: genişlik", "son 7 günde kullanılan farklı olay türü sayısı", ACT_SRC, ACT_NA),
        "act_breadth_w28": ("act: genişlik", "son 28 günde kullanılan farklı olay türü sayısı", ACT_SRC, ACT_NA),
    }
    if c in act_special:
        return act_special[c]
    raise KeyError(c)


REJECTED = """## Tuned LightGBM ile yeniden tarama ve dondurma (WP-02)

Reddedilen aileler tuned LightGBM (Optuna #1, lr 0.02; referans `A_d_p4_lgbm_top1_3s`, 173 sütun) üzerine aynı kuralla yeniden tarandı (`reports/phase4_retest.json`). Yalnızca **act_dd** kabul edildi: seed-42 Δ +0.00037 (5/5 fold), 3 seed ortalama Δ +0.00020, t = 2.23, 11/15 pozitif. Kural sağlanıyor ama sınırda (11/15 alt sınır; seed Δ'ları +0.00037 / +0.00004 / +0.00020). Tuning öncesi aynı aile t = 1.20, 10/15 ile reddedilmişti, yani tuned model aynı bilgiyi biraz daha iyi kullanıyor. Diğer 9 aday (buy_dd, cart_raw, btyd, promo, cluster_k100/k300, hist, histm, hist+histm) seed-42 taramasında elendi (en fazla 3/5 pozitif fold). Özellik kümesi bu noktada donduruldu; act_dd artık kabul edilen kümede.

## Reddedilen aileler

Aşağıdaki Δ'lar untuned LightGBM ile ölçüldü; tuned yeniden taramada da hiçbiri kuralı geçmedi.

- **cart (49 sütun; açık sepet, sepet→alım dönüşümü, LOO ürün dönüşüm oranı, pencereler, fiyat).** Base4 üzerine Δ +0.00009 (ham) / +0.00004 (tekil). base + visit + prod üzerine 3 seed: ortalama Δ +0.00003, t = 0.23, 8/15 pozitif. Sepet bilgisinin büyük kısmı base'teki add_*/remove_* sayım ve recency'lerinde zaten var. Açık sepet özellikleri tek başına da zayıf (en iyisi tek değişkenli AUC ≈ 0.58).
- **buy (101 sütun; pencereler, alım günleri arası boşluklar/gecikme oranı, fiyat, tekrar alınan ürünler).** 3 seed: ortalama Δ +0.00008, t = 0.56, 7/15. Satın alma bilgisini base'teki buy_days, buy_rec, buy_n_dd ve prod'un kategori döngüsü özellikleri taşıyor. Tekil varyant hamdan iyiydi (aynı gün alım tekrarlarının kayıt hatası olmasıyla tutarlı).
- **btyd (3 sütun; BG/NBD: P(alive), 7/14 günlük beklenen alım).** 3 seed: ortalama Δ −0.00006, t = −0.48, 6/15. Not: MLE, a parametresini alt sınıra (1.0001) itti; beklenen alım formülü bu bölgede kararsız. Red, sinyal yokluğundan çok uyumun iç optimumda yakınsamamasından kaynaklanıyor olabilir.
- **dup (13 sütun; kullanıcı başına aynı gün tekrar payı/sayısı).** Base4 üzerine Δ −0.00013. Tekrar sayıları büyük ölçüde hacmin bir vekili.
- **promo (21 sütun; etiketsiz spike günlerine maruziyet, son iki spike dönemi, ilk görülme günü, tek aktif günün bağlamı).** Tam aile ve 4 alt grubun hepsi seed-42 taramasında negatif (−0.00014 … −0.00032). Son spike dönemi (11-04…06) recency ile örtüşüyor. Tek gün aktif kullanıcılar için hedeflenen bağlam özellikleri Q1'de bile −0.0007.
- **cluster (35 sütun; ürün adı kodlarından kategori kümeleri, birlikte ziyaret URL kümeleri, sorgu kümeleri ve bunların LOO istatistikleri; k100/k300).** Tüm varyantlar ve alt gruplar seed-42 taramasında negatif (−0.00004 … −0.00049). Küme düzeyi istatistikler nadir URL'lerde çok daha kararlı (split-half 0.93 vs 0.09), ama modelde zaten bulunan URL düzeyi maksimumların üzerine bilgi eklemiyor.
- **hist / histm (Track B; tarihsel 14 günlük alım oranı, URL/sorgu ileriye dönük alım oranları, snapshot LightGBM skoru).** Δ −0.00018 / −0.00008 (seed 42). hist_model_score tek başına 0.7765 AUC veriyor, ama Track A skoruyla Spearman korelasyonu 0.944: aynı genel eğilimi tekrar öğreniyor.
"""


def main():
    st = state()
    ref = rep(st["ref"])
    gains = ref["gain_by_seed"]
    cols = list(next(iter(gains.values())).keys())
    g = np.mean([[gains[s][c] for c in cols] for s in gains], axis=0)
    order = np.argsort(-g)
    rank = {cols[i]: r + 1 for r, i in enumerate(order)}
    fam = {}
    for n, v in st["specs"]:
        for c in build(n, v).columns:
            if c != "uid":
                fam[c] = n if v is None else f"{n}_{v}"
    lines = [f"# Feature dictionary — reference `{st['ref']}`",
             "",
             f"Current accepted set: {', '.join(f'{n}' + (f'_{v}' if v else '') for n, v in st['specs'])} "
             f"({len(cols)} features; dev OOF 3-seed mean {ref['oof_auc_seed_mean']:.5f}). Gain = LightGBM split gain, "
             "normalised per model, averaged over 5 folds and 3 seeds (fold_s42/7/2024); rank 1 = largest. "
             "dbt / 'gün' = days before the cutoff T0 = 2022-11-10 (1 = 2022-11-09). LOO = leave-one-user-out "
             "(the user's own events are excluded from the id statistic), smoothed towards the global rate with m pseudo-observations. "
             "All features use only events before T0 and no labels (tests/test_leakage.py).",
             "",
             "| # gain | Sütun | Aile | Alt grup | Açıklama | Kaynak tablo(lar) | NaN anlamı | Gain payı |",
             "|---|---|---|---|---|---|---|---|"]
    for c in sorted(cols, key=lambda c: rank[c]):
        sub, d, src, na = describe(c)
        lines.append(f"| {rank[c]} | `{c}` | {fam[c]} | {sub} | {d} | {src} | {na} | {g[cols.index(c)]:.4f} |")
    lines += ["", REJECTED]
    out = ROOT / "reports" / "feature_dictionary.md"
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out, len(cols), "features")


if __name__ == "__main__":
    main()
