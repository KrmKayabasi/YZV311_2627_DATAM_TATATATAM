# Feature dictionary — reference `A_d_p4_lgbm_pruned_3s`

Current accepted set: base, visit, prod, search_raw (40 features; dev OOF 3-seed mean 0.78602) (WP-02 ile 173 özellikten %76.9 budanarak 40 özelliğe donduruldu; `A_d_p4_lgbm_top1_3s` = 0.78528, Δ = +0.00072). Gain = LightGBM split gain, normalised per model, averaged over 5 folds and 3 seeds (fold_s42/7/2024); rank 1 = largest. dbt / 'gün' = days before the cutoff T0 = 2022-11-10 (1 = 2022-11-09). LOO = leave-one-user-out (the user's own events are excluded from the id statistic), smoothed towards the global rate with m pseudo-observations. All features use only events before T0 and no labels (tests/test_leakage.py).

| # gain | Sütun | Aile | Alt grup | Açıklama | Kaynak tablo(lar) | NaN anlamı | Gain payı |
|---|---|---|---|---|---|---|---|
| 1 | `any_rec` | base | base: genel aktivite | herhangi bir olaydan bu yana geçen gün | tüm event tabloları | yok (her kullanıcının en az bir olayı var) | 0.1658 |
| 2 | `visit_rec2` | visit | visit: boşluklar | sondan ikinci ziyaret gününden bu yana geçen gün | page_visit | 2'den az ziyaret günü | 0.0784 |
| 3 | `buy_days` | base | base: recency/frekans | satın alma yapılan farklı gün sayısı | product_buy | yok (sayım; olay yoksa 0) | 0.0779 |
| 4 | `visit_days_w28` | visit | visit: pencereler | son 28 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0584 |
| 5 | `any_n_w7` | base | base: genel aktivite | son 7 gündeki toplam olay satırı | tüm event tabloları | yok (sayım; olay yoksa 0) | 0.0533 |
| 6 | `p_cat_entropy` | prod | prod: çeşitlilik | etkileşimlerin kategori dağılımının entropisi | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0532 |
| 7 | `visit_url_addday_max` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'ler arasında en yüksek 'aynı gün sepete ekleme oranı' (LOO, yumuşatılmış) | page_visit + add_to_cart (tekil) | hiç ziyaret yok | 0.0391 |
| 8 | `visit_rec` | base | base: recency/frekans | son sayfa ziyareti olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | page_visit | kullanıcının hiç sayfa ziyareti olayı yok | 0.0310 |
| 9 | `visit_cnt_w14` | visit | visit: pencereler | son 14 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0276 |
| 10 | `visit_rec_minus_gap` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün − medyan boşluk | page_visit | 2'den az ziyaret günü | 0.0245 |
| 11 | `add_rec` | base | base: recency/frekans | son sepete ekleme olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | add_to_cart | kullanıcının hiç sepete ekleme olayı yok | 0.0239 |
| 12 | `p_cat_overdue_min` | prod | prod: kategori tekrar döngüsü | kullanıcının aldığı kategoriler arasında min(kategoride son alımdan bu yana gün / kategorinin LOO tekrar alım döngüsü) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0215 |
| 13 | `act_days` | base | base: genel aktivite | herhangi bir olay olan farklı gün sayısı | tüm event tabloları | yok (sayım; olay yoksa 0) | 0.0194 |
| 14 | `p_cat_repeat_rate_max` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin en yüksek LOO tekrar alım oranı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0193 |
| 15 | `p_cat_overdue_closest1` | prod | prod: kategori tekrar döngüsü | bu oranın 1'e (döngünün dolduğu ana) en yakın değeri |oran − 1| | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0189 |
| 16 | `visit_url_buyday_max` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'ler arasında en yüksek 'aynı gün alım oranı' (diğer kullanıcıların o URL'yi ziyaret ettiği günlerin aynı gün alım yapılan payı; m=20 ile yumuşatılmış) | page_visit + product_buy (tekil) | hiç ziyaret yok | 0.0179 |
| 17 | `visit_overdue_mean` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün / ortalama boşluk | page_visit | 2'den az ziyaret günü | 0.0168 |
| 18 | `any_first` | base | base: genel aktivite | ilk olaydan bu yana geçen gün (kıdem) | tüm event tabloları | yok | 0.0162 |
| 19 | `buy_price_mean` | base | base: fiyat | satın alınan ürünlerin ortalama fiyat bucket'ı (0–99) | product_buy + product_properties | hiç satın alma yok | 0.0156 |
| 20 | `s_default_share` | search_raw | search: varsayılan sorgu | aramalar içinde varsayılan sorgunun payı | search_query + query_vectors | hiç arama yok | 0.0151 |
| 21 | `s_default_rec` | search_raw | search: varsayılan sorgu | son varsayılan aramadan bu yana gün | search_query + query_vectors | varsayılan arama yok | 0.0148 |
| 22 | `search_rec` | base | base: recency/frekans | son arama olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | search_query | kullanıcının hiç arama olayı yok | 0.0142 |
| 23 | `add_first` | base | base: recency/frekans | ilk sepete ekleme olayından cutoff'a kadar geçen gün | add_to_cart | kullanıcının hiç sepete ekleme olayı yok | 0.0133 |
| 24 | `visit_url_buyday_max_w28` | visit | visit: URL LOO istatistikleri | son 28 günde ziyaret edilen URL'ler arasında en yüksek aynı gün alım oranı | page_visit + product_buy (tekil) | son 28 günde ziyaret yok | 0.0127 |
| 25 | `visit_gap_max` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) en büyüğü | page_visit | 2'den az ziyaret günü | 0.0127 |
| 26 | `p_cat_repeat_rate_mean` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin ortalama LOO tekrar alım oranı (kategoriyi alan DİĞER kullanıcıların ≥2 günde alma payı) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0114 |
| 27 | `p_main_cat_repeat_rate` | prod | prod: kategori tekrar döngüsü | ana kategorinin LOO tekrar alım oranı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0114 |
| 28 | `visit_days_w56` | visit | visit: pencereler | son 56 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0112 |
| 29 | `remove_rec` | base | base: recency/frekans | son sepetten çıkarma olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | remove_from_cart | kullanıcının hiç sepetten çıkarma olayı yok | 0.0108 |
| 30 | `buy_rec` | base | base: recency/frekans | son satın alma olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | product_buy | kullanıcının hiç satın alma olayı yok | 0.0107 |
| 31 | `visit_url_lpop_mean` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'lerin ortalama log(1+popülerlik); popülerlik = URL'yi ziyaret eden DİĞER kullanıcı sayısı | page_visit | hiç ziyaret yok | 0.0107 |
| 32 | `visit_url_popular_share` | visit | visit: URL LOO istatistikleri | ≥ 1000 başka kullanıcının ziyaret ettiği URL'lerin payı | page_visit | hiç ziyaret yok | 0.0103 |
| 33 | `s_nd_first` | search_raw | search: varsayılan sorgu | ilk varsayılan olmayan aramadan bu yana gün | search_query + query_vectors | varsayılan olmayan arama yok | 0.0093 |
| 34 | `remove_first` | base | base: recency/frekans | ilk sepetten çıkarma olayından cutoff'a kadar geçen gün | remove_from_cart | kullanıcının hiç sepetten çıkarma olayı yok | 0.0090 |
| 35 | `visit_url_hi_buyday_rec` | visit | visit: URL LOO istatistikleri | aynı gün alım oranı ≥ 0.5 olan bir URL'nin son ziyaretinden bu yana geçen gün ('yüksek niyetli sayfa' recency'si) | page_visit + product_buy (tekil) | böyle bir URL hiç ziyaret edilmedi | 0.0088 |
| 36 | `s_nd_rec` | search_raw | search: varsayılan sorgu | son varsayılan olmayan aramadan bu yana gün | search_query + query_vectors | varsayılan olmayan arama yok | 0.0087 |
| 37 | `s_q_addday_max` | search_raw | search: sorgu LOO istatistikleri | sorgu kodları arasında en yüksek aynı gün sepete ekleme oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0080 |
| 38 | `visit_cnt_max_day` | visit | visit: yoğunluk | tek günde en yüksek sayfa görüntüleme | page_visit | hiç ziyaret yok | 0.0071 |
| 39 | `visit_url_personal_share` | visit | visit: URL LOO istatistikleri | başka hiç kimsenin ziyaret etmediği URL'lerin payı | page_visit | hiç ziyaret yok | 0.0071 |
| 40 | `remove_n` | base | base: sayımlar | tüm dönemde (140 gün) sepetten çıkarma satır sayısı (ham) | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0039 |

## Budanan Özellikler ve Eleme Gerekçeleri (`WP-02`)

Tüm eleme kararları yalnızca **dev kullanıcıları** (`holdout_val == False`) üzerinde hesaplanmıştır; `holdout_val` mühürlü kalmıştır. Track B (`hist`, `histm`) genişletmesi, `WP-02` tutumluluk ilkesi ve Phase 3/3b negatif/artık bulguları nedeniyle emekliye ayrılmış olup Track B = Track A olarak korunmuştur.

| Aşama | Kalan Özellik | Elenen | Açıklama |
|---|---|---|---|
| Başlangıç (`WP-01`) | 173 | 0 | `base + visit + prod + search_raw` |
| Aşama 1: Alan / tekrar filtresi | 165 | 8 | H1 `buy_n*` kayıt tekrarları, bit-özdeş çapraz aile tekrarları ve `has_purchase_history` |
| Aşama 2: Eş-doğrusallık & sabitlik | 127 | 38 | Sabit sütunlar ve Spearman \|ρ\| ≥ 0.95 & NaN uyumu ≥ 0.98 kümeleri |
| Aşama 3: Null önem eşiği | 85 | 42 | Hedef-karıştırmalı (10 koşu) raw gain ve TreeSHAP p95 kapısı |
| Aşama 4: Top-K tutumluluk kesimi | 40 | 45 | Önceden tanımlı non-inferiority kuralı (`K* = 40`) |

| Sütun | Aile | Aşama | Gerekçe | OOF Perm ΔAUC | OOF \|SHAP\| | 173-feat Gain |
|---|---|---|---|---|---|---|
| `buy_n` | base | 1 | H1 sipariş-hattı kayıt tekrarı (buy_n_dd temiz tekil karşılığı korundu) | — | — | 0.00524 |
| `visit_cnt_w28` | visit | 1 | `visit_n_w28` ile bit-özdeş çapraz aile tekrarı | — | — | 0.00330 |
| `visit_cnt_w7` | visit | 1 | `visit_n_w7` ile bit-özdeş çapraz aile tekrarı | — | — | 0.00112 |
| `buy_n_w28` | base | 1 | H1 sipariş-hattı kayıt tekrarı (buy_n_dd_w28 temiz tekil karşılığı korundu) | — | — | 0.00095 |
| `s_n_w7` | search_raw | 1 | `search_n_w7` ile bit-özdeş çapraz aile tekrarı | — | — | 0.00054 |
| `s_n_w28` | search_raw | 1 | `search_n_w28` ile bit-özdeş çapraz aile tekrarı | — | — | 0.00048 |
| `buy_n_w7` | base | 1 | H1 sipariş-hattı kayıt tekrarı (buy_n_dd_w7 temiz tekil karşılığı korundu) | — | — | 0.00013 |
| `has_purchase_history` | base | 1 | `buy_n_dd > 0` ile birebir özdeş ikili gösterge (segment raporu için `base.parquet` içinde korunur) | — | — | 0.00000 |
| `buy_n_dd` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #1 (|ρ|=0.976, NaN uyumu=1.000; korunan: `buy_days`) | +0.000185 | 0.02434 | 0.01842 |
| `p_top_cat_share` | prod | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #21 (|ρ|=0.992, NaN uyumu=1.000; korunan: `p_cat_entropy`) | +0.000330 | 0.03445 | 0.01355 |
| `buy_skus` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #1 (|ρ|=0.972, NaN uyumu=1.000; korunan: `buy_days`) | +0.000135 | 0.01868 | 0.00980 |
| `p_main_cat_overdue` | prod | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #22 (|ρ|=0.973, NaN uyumu=1.000; korunan: `p_cat_overdue_min`) | +0.000321 | 0.01509 | 0.00669 |
| `visit_n_w28` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #13 (|ρ|=0.973, NaN uyumu=1.000; korunan: `visit_days_w28`) | +0.000099 | 0.01764 | 0.00613 |
| `add_days` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #2 (|ρ|=0.957, NaN uyumu=1.000; korunan: `add_n`) | +0.000008 | 0.00824 | 0.00600 |
| `visit_days_w14` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #18 (|ρ|=0.985, NaN uyumu=1.000; korunan: `visit_cnt_w14`) | +0.000018 | 0.00577 | 0.00507 |
| `visit_overdue_med` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #20 (|ρ|=0.956, NaN uyumu=1.000; korunan: `visit_overdue_mean`) | -0.000016 | 0.01817 | 0.00442 |
| `visit_n` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #11 (|ρ|=0.971, NaN uyumu=1.000; korunan: `visit_urls`, geçişli) | +0.000038 | 0.00429 | 0.00207 |
| `visit_n_w7` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #12 (|ρ|=0.969, NaN uyumu=1.000; korunan: `any_n_w7`) | +0.000019 | 0.00602 | 0.00180 |
| `visit_days_w7` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #12 (|ρ|=0.962, NaN uyumu=1.000; korunan: `any_n_w7`) | +0.000033 | 0.00344 | 0.00169 |
| `add_n_dd_w28` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #4 (|ρ|=0.999, NaN uyumu=1.000; korunan: `add_n_w28`) | -0.000007 | 0.00300 | 0.00163 |
| `visit_rows` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #11 (|ρ|=0.960, NaN uyumu=1.000; korunan: `visit_urls`) | +0.000038 | 0.00352 | 0.00162 |
| `visit_cnt_w56` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #19 (|ρ|=0.950, NaN uyumu=1.000; korunan: `visit_days_w56`) | +0.000018 | 0.00514 | 0.00128 |
| `remove_days` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #5 (|ρ|=0.990, NaN uyumu=1.000; korunan: `remove_n`) | +0.000005 | 0.01063 | 0.00119 |
| `add_n_w7` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #3 (|ρ|=1.000, NaN uyumu=1.000; korunan: `add_n_dd_w7`) | +0.000006 | 0.00136 | 0.00095 |
| `visit_urls_w28` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #13 (|ρ|=0.970, NaN uyumu=1.000; korunan: `visit_days_w28`, geçişli) | -0.000017 | 0.00146 | 0.00091 |
| `visit_days_w4` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #17 (|ρ|=0.996, NaN uyumu=1.000; korunan: `visit_cnt_w4`) | -0.000001 | 0.00221 | 0.00091 |
| `remove_n_dd` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #5 (|ρ|=0.996, NaN uyumu=1.000; korunan: `remove_n`) | +0.000032 | 0.00621 | 0.00089 |
| `add_n_dd` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #2 (|ρ|=0.984, NaN uyumu=1.000; korunan: `add_n`) | -0.000000 | 0.00298 | 0.00081 |
| `search_n_w28` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #10 (|ρ|=0.997, NaN uyumu=1.000; korunan: `s_days_w28`) | +0.000019 | 0.00234 | 0.00079 |
| `search_n` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #8 (|ρ|=0.984, NaN uyumu=1.000; korunan: `search_days`) | +0.000009 | 0.00107 | 0.00066 |
| `visit_urls_w14` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #18 (|ρ|=0.986, NaN uyumu=1.000; korunan: `visit_cnt_w14`) | -0.000007 | 0.00588 | 0.00046 |
| `visit_urls_w3` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #16 (|ρ|=0.998, NaN uyumu=1.000; korunan: `visit_cnt_w3`) | -0.000003 | 0.00086 | 0.00045 |
| `search_n_dd` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #8 (|ρ|=0.984, NaN uyumu=1.000; korunan: `search_days`) | -0.000004 | 0.00141 | 0.00043 |
| `visit_days_w3` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #16 (|ρ|=0.997, NaN uyumu=1.000; korunan: `visit_cnt_w3`) | +0.000000 | 0.00104 | 0.00041 |
| `s_days_w7` | search_raw | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #9 (|ρ|=0.999, NaN uyumu=1.000; korunan: `search_n_w7`) | -0.000005 | 0.00087 | 0.00034 |
| `search_n_dd_w28` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #10 (|ρ|=0.997, NaN uyumu=1.000; korunan: `s_days_w28`) | +0.000003 | 0.00115 | 0.00032 |
| `visit_urls_w1` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #14 (|ρ|=1.000, NaN uyumu=1.000; korunan: `visit_cnt_w1`) | -0.000017 | 0.00069 | 0.00032 |
| `visit_urls_w7` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #12 (|ρ|=0.964, NaN uyumu=1.000; korunan: `any_n_w7`) | -0.000007 | 0.00090 | 0.00028 |
| `visit_days_w2` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #15 (|ρ|=0.998, NaN uyumu=1.000; korunan: `visit_cnt_w2`) | -0.000005 | 0.00036 | 0.00023 |
| `visit_urls_w2` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #15 (|ρ|=0.999, NaN uyumu=1.000; korunan: `visit_cnt_w2`) | -0.000001 | 0.00066 | 0.00022 |
| `remove_n_dd_w28` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #7 (|ρ|=1.000, NaN uyumu=1.000; korunan: `remove_n_w28`) | +0.000002 | 0.00086 | 0.00021 |
| `visit_urls_w4` | visit | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #17 (|ρ|=0.997, NaN uyumu=1.000; korunan: `visit_cnt_w4`) | -0.000001 | 0.00034 | 0.00019 |
| `s_nd_distinct_w28` | search_raw | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #24 (|ρ|=1.000, NaN uyumu=1.000; korunan: `s_nd_n_w28`) | +0.000001 | 0.00027 | 0.00013 |
| `search_n_dd_w7` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #9 (|ρ|=1.000, NaN uyumu=1.000; korunan: `search_n_w7`) | +0.000007 | 0.00031 | 0.00012 |
| `s_nd_n_w7` | search_raw | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #23 (|ρ|=1.000, NaN uyumu=1.000; korunan: `s_nd_distinct_w7`) | -0.000011 | 0.00023 | 0.00007 |
| `remove_n_w7` | base | 2 | Yüksek doğrusal/sıralı eş-doğrusallık kümesi #6 (|ρ|=1.000, NaN uyumu=1.000; korunan: `remove_n_dd_w7`) | -0.000002 | 0.00022 | 0.00007 |
| `visit_url_addday_max_w7` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 537.4 vs p95 332.8, SHAP: 0.00217 vs p95 0.00323) | +0.000050 | 0.00570 | 0.00878 |
| `visit_url_buyday_wmean` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 1503.3 vs p95 803.4, SHAP: 0.00855 vs p95 0.00999) | +0.000168 | 0.01313 | 0.00507 |
| `visit_gap_cv` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 949.5 vs p95 952.2, SHAP: 0.00657 vs p95 0.01012) | +0.000081 | 0.00821 | 0.00401 |
| `visit_mom_14v42` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 398.7 vs p95 501.6, SHAP: 0.00410 vs p95 0.00730) | +0.000095 | 0.00622 | 0.00387 |
| `p_svd02` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 798.4 vs p95 603.9, SHAP: 0.00433 vs p95 0.00563) | +0.000039 | 0.00928 | 0.00356 |
| `visit_url_buyday_mean` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 772.8 vs p95 742.7, SHAP: 0.00403 vs p95 0.00853) | +0.000166 | 0.00759 | 0.00344 |
| `visit_url_addday_mean` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 775.6 vs p95 710.9, SHAP: 0.00579 vs p95 0.00840) | -0.000002 | 0.00900 | 0.00341 |
| `visit_urls_per_day` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 678.3 vs p95 614.8, SHAP: 0.00790 vs p95 0.00987) | +0.000106 | 0.01095 | 0.00340 |
| `p_sku_lpop_mean` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 667.4 vs p95 873.5, SHAP: 0.00418 vs p95 0.01293) | +0.000061 | 0.00719 | 0.00308 |
| `p_svd11` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 647.4 vs p95 797.1, SHAP: 0.00484 vs p95 0.00923) | +0.000094 | 0.00759 | 0.00296 |
| `p_name_ham_mean_last5` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 806.6 vs p95 826.8, SHAP: 0.00809 vs p95 0.00676) | +0.000036 | 0.00922 | 0.00268 |
| `p_svd10` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 746.7 vs p95 793.8, SHAP: 0.00830 vs p95 0.00983) | -0.000036 | 0.00681 | 0.00266 |
| `p_svd09` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 750.7 vs p95 649.6, SHAP: 0.00571 vs p95 0.00857) | -0.000035 | 0.00568 | 0.00258 |
| `visit_url_buyday_max_w7` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 727.3 vs p95 319.4, SHAP: 0.00230 vs p95 0.00323) | +0.000052 | 0.00286 | 0.00234 |
| `s_q_buyday_mean` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 529.3 vs p95 573.9, SHAP: 0.00588 vs p95 0.00617) | +0.000058 | 0.00848 | 0.00211 |
| `visit_gap_last` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 431.2 vs p95 466.7, SHAP: 0.00367 vs p95 0.00481) | +0.000019 | 0.00345 | 0.00198 |
| `visit_urls` | base | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 380.3 vs p95 333.9, SHAP: 0.00497 vs p95 0.00563) | +0.000072 | 0.00644 | 0.00178 |
| `visit_url_buyday_mean_w7` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 490.6 vs p95 467.0, SHAP: 0.00231 vs p95 0.00446) | -0.000001 | 0.00227 | 0.00175 |
| `s_q_lpop_mean` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 447.1 vs p95 488.3, SHAP: 0.00381 vs p95 0.00542) | -0.000009 | 0.00365 | 0.00170 |
| `p_cat_trend_mean_w14` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 471.5 vs p95 479.8, SHAP: 0.00308 vs p95 0.00362) | +0.000058 | 0.00291 | 0.00167 |
| `visit_cnt_last_day` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 505.0 vs p95 512.4, SHAP: 0.00766 vs p95 0.00794) | +0.000072 | 0.00980 | 0.00164 |
| `p_sku_trend_mean_w14` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 646.5 vs p95 376.4, SHAP: 0.00413 vs p95 0.00472) | +0.000017 | 0.00337 | 0.00164 |
| `p_name_ham_max_last5` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 409.9 vs p95 415.9, SHAP: 0.00249 vs p95 0.00517) | +0.000012 | 0.00245 | 0.00138 |
| `p_sku_personal_share` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 517.0 vs p95 417.1, SHAP: 0.00524 vs p95 0.00842) | -0.000024 | 0.00292 | 0.00127 |
| `search_days` | base | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 220.0 vs p95 119.6, SHAP: 0.00147 vs p95 0.00215) | +0.000019 | 0.00458 | 0.00120 |
| `s_ham_mean_last5` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 252.7 vs p95 452.8, SHAP: 0.00269 vs p95 0.00633) | -0.000026 | 0.00231 | 0.00105 |
| `p_fast_cat_share` | prod | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 342.2 vs p95 239.8, SHAP: 0.00166 vs p95 0.00259) | +0.000009 | 0.00207 | 0.00102 |
| `visit_gap_min` | visit | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 89.4 vs p95 236.0, SHAP: 0.00117 vs p95 0.00381) | -0.000007 | 0.00146 | 0.00083 |
| `s_n_w56` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 215.8 vs p95 255.6, SHAP: 0.00279 vs p95 0.00289) | +0.000025 | 0.00169 | 0.00071 |
| `s_ham_max_last5` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 213.6 vs p95 319.4, SHAP: 0.00212 vs p95 0.00243) | +0.000023 | 0.00219 | 0.00059 |
| `s_n_w4` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 107.6 vs p95 93.1, SHAP: 0.00090 vs p95 0.00120) | +0.000002 | 0.00089 | 0.00054 |
| `add_n_w28` | base | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 90.8 vs p95 241.5, SHAP: 0.00109 vs p95 0.00334) | +0.000003 | 0.00137 | 0.00051 |
| `s_ham_last2` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 147.5 vs p95 174.6, SHAP: 0.00152 vs p95 0.00343) | +0.000013 | 0.00165 | 0.00047 |
| `s_nd_distinct_w140` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 48.9 vs p95 190.9, SHAP: 0.00135 vs p95 0.00477) | +0.000014 | 0.00102 | 0.00045 |
| `s_n_w14` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 110.5 vs p95 170.9, SHAP: 0.00060 vs p95 0.00395) | +0.000001 | 0.00069 | 0.00040 |
| `buy_n_dd_w28` | base | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 134.0 vs p95 81.0, SHAP: 0.00091 vs p95 0.00155) | +0.000010 | 0.00111 | 0.00039 |
| `s_n_w2` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 119.7 vs p95 104.4, SHAP: 0.00087 vs p95 0.00090) | +0.000003 | 0.00067 | 0.00026 |
| `s_q_addday_max_w7` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 142.8 vs p95 115.7, SHAP: 0.00083 vs p95 0.00135) | -0.000016 | 0.00060 | 0.00022 |
| `s_nd_n_w28` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 45.9 vs p95 114.2, SHAP: 0.00070 vs p95 0.00160) | +0.000006 | 0.00038 | 0.00017 |
| `buy_n_dd_w7` | base | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 31.8 vs p95 66.9, SHAP: 0.00021 vs p95 0.00099) | -0.000005 | 0.00030 | 0.00009 |
| `remove_n_dd_w7` | base | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 19.9 vs p95 45.5, SHAP: 0.00015 vs p95 0.00070) | -0.000001 | 0.00009 | 0.00008 |
| `s_nd_distinct_w7` | search_raw | 3 | Hedef-karıştırmalı null önem eşiğini geçemedi (gain: 8.1 vs p95 18.8, SHAP: 0.00016 vs p95 0.00047) | -0.000001 | 0.00006 | 0.00003 |
| `visit_url_lpop_mean_w7` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #51, K*=40) | +0.000065 | 0.01029 | 0.00689 |
| `p_svd03` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | +0.000301 | 0.01738 | 0.00602 |
| `buy_first` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #47, K*=40) | +0.000260 | 0.00893 | 0.00551 |
| `p_cats` | prod | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #72, K*=40) | +0.000022 | 0.00443 | 0.00541 |
| `p_main_cat_cycle` | prod | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #43, K*=40) | +0.000260 | 0.00951 | 0.00518 |
| `visit_first` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #45, K*=40) | +0.000125 | 0.01027 | 0.00486 |
| `p_cat_cycle_min` | prod | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #44, K*=40) | +0.000201 | 0.00932 | 0.00452 |
| `p_svd06` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | +0.000095 | 0.01282 | 0.00447 |
| `visit_gap_std` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #49, K*=40) | +0.000074 | 0.01048 | 0.00393 |
| `visit_gap_mean` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #61, K*=40) | +0.000016 | 0.01187 | 0.00389 |
| `visit_cnt_per_day` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #53, K*=40) | +0.000027 | 0.01298 | 0.00354 |
| `p_svd07` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | +0.000005 | 0.00889 | 0.00330 |
| `p_svd04` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | -0.000043 | 0.00810 | 0.00328 |
| `p_svd05` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | +0.000031 | 0.01027 | 0.00317 |
| `visit_mom_7v28` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #75, K*=40) | -0.000023 | 0.00952 | 0.00315 |
| `s_q_addday_mean` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #42, K*=40) | +0.000124 | 0.01502 | 0.00312 |
| `p_svd00` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | +0.000022 | 0.01097 | 0.00306 |
| `p_svd01` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | -0.000022 | 0.00572 | 0.00277 |
| `s_q_buyday_max` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #50, K*=40) | +0.000086 | 0.00995 | 0.00271 |
| `p_svd08` | prod | 4 | Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*=40) | +0.000005 | 0.00660 | 0.00268 |
| `visit_cnt_w1` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #52, K*=40) | +0.000103 | 0.00696 | 0.00266 |
| `visit_gap_med` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #59, K*=40) | +0.000032 | 0.00991 | 0.00258 |
| `search_first` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #65, K*=40) | +0.000068 | 0.00500 | 0.00248 |
| `visit_mom_4v28` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #67, K*=40) | +0.000026 | 0.00624 | 0.00244 |
| `visit_url_hi_addday_rec` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #57, K*=40) | +0.000069 | 0.00731 | 0.00240 |
| `s_max_repeat` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #63, K*=40) | +0.000052 | 0.00631 | 0.00211 |
| `add_n` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #48, K*=40) | +0.000101 | 0.01016 | 0.00207 |
| `s_nd_diversity` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #54, K*=40) | +0.000057 | 0.00900 | 0.00205 |
| `visit_days` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #56, K*=40) | +0.000047 | 0.00925 | 0.00203 |
| `visit_mom_2v28` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #71, K*=40) | +0.000018 | 0.00555 | 0.00196 |
| `visit_cnt_w4` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #66, K*=40) | +0.000061 | 0.00512 | 0.00191 |
| `p_sku_trend_max_w14` | prod | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #60, K*=40) | +0.000115 | 0.00542 | 0.00164 |
| `s_q_lpop_last` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #84, K*=40) | -0.000039 | 0.00481 | 0.00141 |
| `s_requery_share` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #62, K*=40) | +0.000036 | 0.00760 | 0.00141 |
| `visit_cnt_w3` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #79, K*=40) | +0.000002 | 0.00247 | 0.00139 |
| `visit_cnt_w2` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #78, K*=40) | +0.000003 | 0.00252 | 0.00134 |
| `s_default_n` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #64, K*=40) | +0.000086 | 0.00412 | 0.00131 |
| `s_days_w28` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #73, K*=40) | +0.000029 | 0.00319 | 0.00124 |
| `visit_urls_w56` | visit | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #81, K*=40) | -0.000003 | 0.00323 | 0.00115 |
| `s_q_personal_share` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #83, K*=40) | -0.000016 | 0.00351 | 0.00106 |
| `add_n_dd_w7` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #76, K*=40) | +0.000016 | 0.00253 | 0.00090 |
| `search_n_w7` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #70, K*=40) | +0.000057 | 0.00284 | 0.00085 |
| `remove_n_w28` | base | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #68, K*=40) | +0.000091 | 0.00267 | 0.00047 |
| `s_q_buyday_max_w7` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #85, K*=40) | -0.000011 | 0.00061 | 0.00032 |
| `s_n_w1` | search_raw | 4 | Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #82, K*=40) | +0.000009 | 0.00110 | 0.00030 |

## Reddedilen aileler

- **cart (49 sütun; açık sepet, sepet→alım dönüşümü, LOO ürün dönüşüm oranı, pencereler, fiyat).** Base4 üzerine Δ +0.00009 (ham) / +0.00004 (tekil). base + visit + prod üzerine 3 seed: ortalama Δ +0.00003, t = 0.23, 8/15 pozitif. Sepet bilgisinin büyük kısmı base'teki add_*/remove_* sayım ve recency'lerinde zaten var. Açık sepet özellikleri tek başına da zayıf (en iyisi tek değişkenli AUC ≈ 0.58).
- **buy (101 sütun; pencereler, alım günleri arası boşluklar/gecikme oranı, fiyat, tekrar alınan ürünler).** 3 seed: ortalama Δ +0.00008, t = 0.56, 7/15. Satın alma bilgisini base'teki buy_days, buy_rec, buy_n_dd ve prod'un kategori döngüsü özellikleri taşıyor. Tekil varyant hamdan iyiydi (aynı gün alım tekrarlarının kayıt hatası olmasıyla tutarlı).
- **act (122 sütun; tüm olay türleri üzerinden pencereler, momentum, aktif gün serileri, karışım payları, sönümlenen sayımlar).** Visit üzerine sınırdaydı (+0.00026). Prod da eklenince 3 seed: ortalama Δ +0.00015, t = 1.20, 10/15. Genel aktivite bilgisi base (any_rec, act_days) ve visit pencerelerinde zaten var.
- **btyd (3 sütun; BG/NBD: P(alive), 7/14 günlük beklenen alım).** 3 seed: ortalama Δ −0.00006, t = −0.48, 6/15. Not: MLE, a parametresini alt sınıra (1.0001) itti; beklenen alım formülü bu bölgede kararsız. Red, sinyal yokluğundan çok uyumun iç optimumda yakınsamamasından kaynaklanıyor olabilir.
- **dup (13 sütun; kullanıcı başına aynı gün tekrar payı/sayısı).** Base4 üzerine Δ −0.00013. Tekrar sayıları büyük ölçüde hacmin bir vekili.
- **promo (21 sütun; etiketsiz spike günlerine maruziyet, son iki spike dönemi, ilk görülme günü, tek aktif günün bağlamı).** Tam aile ve 4 alt grubun hepsi seed-42 taramasında negatif (−0.00014 … −0.00032). Son spike dönemi (11-04…06) recency ile örtüşüyor. Tek gün aktif kullanıcılar için hedeflenen bağlam özellikleri Q1'de bile −0.0007.
- **cluster (35 sütun; ürün adı kodlarından kategori kümeleri, birlikte ziyaret URL kümeleri, sorgu kümeleri ve bunların LOO istatistikleri; k100/k300).** Tüm varyantlar ve alt gruplar seed-42 taramasında negatif (−0.00004 … −0.00049). Küme düzeyi istatistikler nadir URL'lerde çok daha kararlı (split-half 0.93 vs 0.09), ama modelde zaten bulunan URL düzeyi maksimumların üzerine bilgi eklemiyor.
- **hist / histm (Track B; tarihsel 14 günlük alım oranı, URL/sorgu ileriye dönük alım oranları, snapshot LightGBM skoru).** Δ −0.00018 / −0.00008 (seed 42). hist_model_score tek başına 0.7765 AUC veriyor, ama Track A skoruyla Spearman korelasyonu 0.944: aynı genel eğilimi tekrar öğreniyor.

