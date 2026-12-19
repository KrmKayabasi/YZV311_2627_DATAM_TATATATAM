# Feature dictionary — reference `A_d_p4t_act_dd_3s`

Current accepted set: base, visit, prod, search_raw, act_dd (238 features; dev OOF 3-seed mean 0.78549). Gain = LightGBM split gain, normalised per model, averaged over 5 folds and 3 seeds (fold_s42/7/2024); rank 1 = largest. dbt / 'gün' = days before the cutoff T0 = 2022-11-10 (1 = 2022-11-09). LOO = leave-one-user-out (the user's own events are excluded from the id statistic), smoothed towards the global rate with m pseudo-observations. All features use only events before T0 and no labels (tests/test_leakage.py).

| # gain | Sütun | Aile | Alt grup | Açıklama | Kaynak tablo(lar) | NaN anlamı | Gain payı |
|---|---|---|---|---|---|---|---|
| 1 | `act_rec_minus_gap` | act_dd | act: boşluklar | son aktif günden bu yana geçen gün − medyan boşluk | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.1281 |
| 2 | `act_rec2` | act_dd | act: boşluklar | sondan ikinci aktif günden cutoff'a kadar geçen gün | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0570 |
| 3 | `any_rec` | base | base: genel aktivite | herhangi bir olaydan bu yana geçen gün | tüm event tabloları | yok (her kullanıcının en az bir olayı var) | 0.0525 |
| 4 | `buy_days` | base | base: recency/frekans | satın alma yapılan farklı gün sayısı | product_buy | yok (sayım; olay yoksa 0) | 0.0514 |
| 5 | `act_days_w28` | act_dd | act: pencereler | son 28 günde herhangi bir olay olan farklı gün sayısı | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0482 |
| 6 | `act_overdue_mean` | act_dd | act: boşluklar | son aktif günden bu yana geçen gün / ortalama boşluk | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0301 |
| 7 | `visit_url_addday_max` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'ler arasında en yüksek 'aynı gün sepete ekleme oranı' (LOO, yumuşatılmış) | page_visit + add_to_cart (tekil) | hiç ziyaret yok | 0.0277 |
| 8 | `act_days_w14` | act_dd | act: pencereler | son 14 günde herhangi bir olay olan farklı gün sayısı | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0253 |
| 9 | `p_cat_entropy` | prod | prod: çeşitlilik | etkileşimlerin kategori dağılımının entropisi | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0202 |
| 10 | `act_ev_w14` | act_dd | act: pencereler | son 14 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0177 |
| 11 | `buy_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) satın alma satır sayısı (aynı gün tekrarları silinmiş) | product_buy (tekil) | yok (sayım; olay yoksa 0) | 0.0171 |
| 12 | `visit_url_buyday_max` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'ler arasında en yüksek 'aynı gün alım oranı' (diğer kullanıcıların o URL'yi ziyaret ettiği günlerin aynı gün alım yapılan payı; m=20 ile yumuşatılmış) | page_visit + product_buy (tekil) | hiç ziyaret yok | 0.0136 |
| 13 | `act_breadth` | act_dd | act: genişlik | kullanılan farklı olay türü sayısı (1–5) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0118 |
| 14 | `act_dec28_buy` | act_dd | act: sönümlenen sayımlar | satın alma olaylarının yarı ömrü 28 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç satın alma olayı olmayan aktif kullanıcıda 0) | 0.0109 |
| 15 | `add_rec` | base | base: recency/frekans | son sepete ekleme olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | add_to_cart | kullanıcının hiç sepete ekleme olayı yok | 0.0109 |
| 16 | `p_top_cat_share` | prod | prod: çeşitlilik | en sık kategorinin etkileşim payı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0097 |
| 17 | `visit_rec` | base | base: recency/frekans | son sayfa ziyareti olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | page_visit | kullanıcının hiç sayfa ziyareti olayı yok | 0.0094 |
| 18 | `act_mix_add_w28` | act_dd | act: olay karışımı | son 28 gündeki olayların içinde sepete ekleme payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0092 |
| 19 | `act_mix_visit` | act_dd | act: olay karışımı | tüm olayların içinde sayfa ziyareti payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0092 |
| 20 | `buy_skus` | base | base: sayımlar | satın alınan farklı ürün sayısı | product_buy | yok (sayım; olay yoksa 0) | 0.0091 |
| 21 | `p_cat_repeat_rate_max` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin en yüksek LOO tekrar alım oranı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0091 |
| 22 | `visit_rec2` | visit | visit: boşluklar | sondan ikinci ziyaret gününden bu yana geçen gün | page_visit | 2'den az ziyaret günü | 0.0086 |
| 23 | `s_default_rec` | search_raw | search: varsayılan sorgu | son varsayılan aramadan bu yana gün | search_query + query_vectors | varsayılan arama yok | 0.0086 |
| 24 | `buy_price_mean` | base | base: fiyat | satın alınan ürünlerin ortalama fiyat bucket'ı (0–99) | product_buy + product_properties | hiç satın alma yok | 0.0084 |
| 25 | `act_mix_remove_w28` | act_dd | act: olay karışımı | son 28 gündeki olayların içinde sepetten çıkarma payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0080 |
| 26 | `s_default_share` | search_raw | search: varsayılan sorgu | aramalar içinde varsayılan sorgunun payı | search_query + query_vectors | hiç arama yok | 0.0072 |
| 27 | `p_cat_overdue_min` | prod | prod: kategori tekrar döngüsü | kullanıcının aldığı kategoriler arasında min(kategoride son alımdan bu yana gün / kategorinin LOO tekrar alım döngüsü) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0072 |
| 28 | `act_days_w56` | act_dd | act: pencereler | son 56 günde herhangi bir olay olan farklı gün sayısı | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0072 |
| 29 | `act_day_density` | act_dd | act: yoğunluk | aktif gün sayısı / ilk olaydan bu yana geçen gün | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0070 |
| 30 | `act_gap_max` | act_dd | act: boşluklar | ardışık aktif günler arası boşlukların en büyüğü | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0066 |
| 31 | `visit_url_lpop_mean` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'lerin ortalama log(1+popülerlik); popülerlik = URL'yi ziyaret eden DİĞER kullanıcı sayısı | page_visit | hiç ziyaret yok | 0.0065 |
| 32 | `p_cat_overdue_closest1` | prod | prod: kategori tekrar döngüsü | bu oranın 1'e (döngünün dolduğu ana) en yakın değeri |oran − 1| | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0065 |
| 33 | `p_main_cat_repeat_rate` | prod | prod: kategori tekrar döngüsü | ana kategorinin LOO tekrar alım oranı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0064 |
| 34 | `p_cat_repeat_rate_mean` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin ortalama LOO tekrar alım oranı (kategoriyi alan DİĞER kullanıcıların ≥2 günde alma payı) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0059 |
| 35 | `act_overdue_med` | act_dd | act: boşluklar | son aktif günden bu yana geçen gün / medyan boşluk (gecikme oranı) | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0057 |
| 36 | `visit_url_popular_share` | visit | visit: URL LOO istatistikleri | ≥ 1000 başka kullanıcının ziyaret ettiği URL'lerin payı | page_visit | hiç ziyaret yok | 0.0055 |
| 37 | `act_ev_w28` | act_dd | act: pencereler | son 28 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0053 |
| 38 | `visit_url_hi_buyday_rec` | visit | visit: URL LOO istatistikleri | aynı gün alım oranı ≥ 0.5 olan bir URL'nin son ziyaretinden bu yana geçen gün ('yüksek niyetli sayfa' recency'si) | page_visit + product_buy (tekil) | böyle bir URL hiç ziyaret edilmedi | 0.0052 |
| 39 | `any_first` | base | base: genel aktivite | ilk olaydan bu yana geçen gün (kıdem) | tüm event tabloları | yok | 0.0051 |
| 40 | `visit_url_lpop_mean_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'lerin ortalama log popülerliği | page_visit | son 7 günde ziyaret yok | 0.0048 |
| 41 | `remove_rec` | base | base: recency/frekans | son sepetten çıkarma olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | remove_from_cart | kullanıcının hiç sepetten çıkarma olayı yok | 0.0048 |
| 42 | `p_main_cat_cycle` | prod | prod: kategori tekrar döngüsü | ana kategorinin (en çok alım günü olan) LOO tekrar döngüsü | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0047 |
| 43 | `visit_days_w28` | visit | visit: pencereler | son 28 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0046 |
| 44 | `act_days_w7` | act_dd | act: pencereler | son 7 günde herhangi bir olay olan farklı gün sayısı | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0044 |
| 45 | `remove_first` | base | base: recency/frekans | ilk sepetten çıkarma olayından cutoff'a kadar geçen gün | remove_from_cart | kullanıcının hiç sepetten çıkarma olayı yok | 0.0044 |
| 46 | `act_days` | base | base: genel aktivite | herhangi bir olay olan farklı gün sayısı | tüm event tabloları | yok (sayım; olay yoksa 0) | 0.0044 |
| 47 | `s_nd_first` | search_raw | search: varsayılan sorgu | ilk varsayılan olmayan aramadan bu yana gün | search_query + query_vectors | varsayılan olmayan arama yok | 0.0043 |
| 48 | `p_main_cat_overdue` | prod | prod: kategori tekrar döngüsü | ana kategoride son alımdan bu yana gün / döngü | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0042 |
| 49 | `p_svd03` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 4. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0042 |
| 50 | `add_days` | base | base: recency/frekans | sepete ekleme yapılan farklı gün sayısı | add_to_cart | yok (sayım; olay yoksa 0) | 0.0042 |
| 51 | `add_first` | base | base: recency/frekans | ilk sepete ekleme olayından cutoff'a kadar geçen gün | add_to_cart | kullanıcının hiç sepete ekleme olayı yok | 0.0039 |
| 52 | `buy_n` | base | base: sayımlar | tüm dönemde (140 gün) satın alma satır sayısı (ham) | product_buy | yok (sayım; olay yoksa 0) | 0.0038 |
| 53 | `visit_url_buyday_wmean` | visit | visit: URL LOO istatistikleri | sayfa görüntülemeyle ağırlıklı ortalama aynı gün alım oranı | page_visit + product_buy (tekil) | hiç ziyaret yok | 0.0038 |
| 54 | `p_cat_cycle_min` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin en kısa LOO tekrar alım döngüsü (gün) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0038 |
| 55 | `p_cats` | prod | prod: çeşitlilik | etkileşilen (alım/sepet/çıkarma) farklı kategori sayısı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | yok (sayım; olay yoksa 0) | 0.0037 |
| 56 | `act_gap_mean` | act_dd | act: boşluklar | ardışık aktif günler arası boşlukların ortalaması | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0036 |
| 57 | `buy_rec` | base | base: recency/frekans | son satın alma olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | product_buy | kullanıcının hiç satın alma olayı yok | 0.0035 |
| 58 | `visit_first` | base | base: recency/frekans | ilk sayfa ziyareti olayından cutoff'a kadar geçen gün | page_visit | kullanıcının hiç sayfa ziyareti olayı yok | 0.0034 |
| 59 | `act_gap_std` | act_dd | act: boşluklar | ardışık aktif günler arası boşlukların standart sapması | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0034 |
| 60 | `buy_first` | base | base: recency/frekans | ilk satın alma olayından cutoff'a kadar geçen gün | product_buy | kullanıcının hiç satın alma olayı yok | 0.0034 |
| 61 | `s_nd_rec` | search_raw | search: varsayılan sorgu | son varsayılan olmayan aramadan bu yana gün | search_query + query_vectors | varsayılan olmayan arama yok | 0.0033 |
| 62 | `search_rec` | base | base: recency/frekans | son arama olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | search_query | kullanıcının hiç arama olayı yok | 0.0033 |
| 63 | `visit_url_buyday_max_w28` | visit | visit: URL LOO istatistikleri | son 28 günde ziyaret edilen URL'ler arasında en yüksek aynı gün alım oranı | page_visit + product_buy (tekil) | son 28 günde ziyaret yok | 0.0031 |
| 64 | `visit_url_buyday_mean` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'lerin ortalama aynı gün alım oranı | page_visit + product_buy (tekil) | hiç ziyaret yok | 0.0031 |
| 65 | `act_gap_cv` | act_dd | act: boşluklar | ardışık aktif günler arası boşlukların değişim katsayısı (std / ortalama) | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0031 |
| 66 | `visit_url_personal_share` | visit | visit: URL LOO istatistikleri | başka hiç kimsenin ziyaret etmediği URL'lerin payı | page_visit | hiç ziyaret yok | 0.0031 |
| 67 | `visit_url_addday_max_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'ler arasında en yüksek aynı gün sepete ekleme oranı | page_visit + add_to_cart (tekil) | son 7 günde ziyaret yok | 0.0031 |
| 68 | `visit_url_addday_mean` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'lerin ortalama aynı gün sepete ekleme oranı | page_visit + add_to_cart (tekil) | hiç ziyaret yok | 0.0030 |
| 69 | `act_ev_w4` | act_dd | act: pencereler | son 4 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0030 |
| 70 | `act_dec3_visit` | act_dd | act: sönümlenen sayımlar | sayfa ziyareti olaylarının yarı ömrü 3 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sayfa ziyareti olayı olmayan aktif kullanıcıda 0) | 0.0029 |
| 71 | `act_dec28_add` | act_dd | act: sönümlenen sayımlar | sepete ekleme olaylarının yarı ömrü 28 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sepete ekleme olayı olmayan aktif kullanıcıda 0) | 0.0028 |
| 72 | `act_ev_per_day` | act_dd | act: yoğunluk | aktif gün başına olay sayısı | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0027 |
| 73 | `act_dec7_buy` | act_dd | act: sönümlenen sayımlar | satın alma olaylarının yarı ömrü 7 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç satın alma olayı olmayan aktif kullanıcıda 0) | 0.0027 |
| 74 | `any_n_w7` | base | base: genel aktivite | son 7 gündeki toplam olay satırı | tüm event tabloları | yok (sayım; olay yoksa 0) | 0.0027 |
| 75 | `p_svd06` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 7. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0027 |
| 76 | `act_ev_w7` | act_dd | act: pencereler | son 7 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0026 |
| 77 | `act_dec3_add` | act_dd | act: sönümlenen sayımlar | sepete ekleme olaylarının yarı ömrü 3 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sepete ekleme olayı olmayan aktif kullanıcıda 0) | 0.0026 |
| 78 | `visit_gap_max` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) en büyüğü | page_visit | 2'den az ziyaret günü | 0.0026 |
| 79 | `act_mix_remove` | act_dd | act: olay karışımı | tüm olayların içinde sepetten çıkarma payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0026 |
| 80 | `act_dec3_buy` | act_dd | act: sönümlenen sayımlar | satın alma olaylarının yarı ömrü 3 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç satın alma olayı olmayan aktif kullanıcıda 0) | 0.0025 |
| 81 | `p_name_ham_mean_last5` | prod | prod: ad kodu benzerliği | son 5 farklı ürünün ad kodları (PQ) arasındaki ortalama Hamming benzerliği (eşit pozisyon sayısı, 0–16) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | 2'den az farklı ürün | 0.0025 |
| 82 | `p_svd02` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 3. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0024 |
| 83 | `act_mix_add` | act_dd | act: olay karışımı | tüm olayların içinde sepete ekleme payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0024 |
| 84 | `s_q_addday_max` | search_raw | search: sorgu LOO istatistikleri | sorgu kodları arasında en yüksek aynı gün sepete ekleme oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0024 |
| 85 | `p_sku_lpop_mean` | prod | prod: popülerlik/trend | alınan/sepete eklenen ürünlerin ortalama log LOO popülerliği | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet yok | 0.0024 |
| 86 | `visit_url_hi_addday_rec` | visit | visit: URL LOO istatistikleri | aynı gün sepete ekleme oranı ≥ 0.5 olan bir URL'nin son ziyaretinden bu yana geçen gün | page_visit + add_to_cart (tekil) | böyle bir URL hiç ziyaret edilmedi | 0.0024 |
| 87 | `p_svd00` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 1. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0023 |
| 88 | `visit_mom_14v42` | visit | visit: momentum | son 14 gündeki günlük ziyaret hızı / önceki 42 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0023 |
| 89 | `act_mix_search_w28` | act_dd | act: olay karışımı | son 28 gündeki olayların içinde arama payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0023 |
| 90 | `visit_cnt_max_day` | visit | visit: yoğunluk | tek günde en yüksek sayfa görüntüleme | page_visit | hiç ziyaret yok | 0.0023 |
| 91 | `act_mix_buy` | act_dd | act: olay karışımı | tüm olayların içinde satın alma payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0023 |
| 92 | `act_ev_w56` | act_dd | act: pencereler | son 56 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0022 |
| 93 | `visit_urls_per_day` | visit | visit: yoğunluk | aktif gün başına ortalama farklı URL | page_visit | hiç ziyaret yok | 0.0022 |
| 94 | `p_svd05` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 6. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0022 |
| 95 | `p_svd10` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 11. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0022 |
| 96 | `s_q_addday_mean` | search_raw | search: sorgu LOO istatistikleri | ortalama aynı gün sepete ekleme oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0022 |
| 97 | `p_svd07` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 8. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0022 |
| 98 | `visit_urls` | base | base: sayımlar | ziyaret edilen farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0022 |
| 99 | `visit_gap_cv` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) değişim katsayısı (std/ortalama) | page_visit | 2'den az ziyaret günü | 0.0022 |
| 100 | `visit_cnt_per_day` | visit | visit: yoğunluk | aktif ziyaret günü başına ortalama sayfa görüntüleme | page_visit | hiç ziyaret yok | 0.0022 |
| 101 | `act_ev_w1` | act_dd | act: pencereler | son 1 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0021 |
| 102 | `p_svd04` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 5. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0021 |
| 103 | `s_q_buyday_max` | search_raw | search: sorgu LOO istatistikleri | sorgu kodları arasında en yüksek aynı gün alım oranı (LOO, yumuşatılmış) | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0020 |
| 104 | `p_svd11` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 12. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0020 |
| 105 | `p_svd01` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 2. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0020 |
| 106 | `s_default_n` | search_raw | search: varsayılan sorgu | varsayılan/boş sorgu kodunun (tüm aramaların ~%30'u) kullanım sayısı | search_query + query_vectors | yok (sayım; olay yoksa 0) | 0.0019 |
| 107 | `visit_overdue_mean` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün / ortalama boşluk | page_visit | 2'den az ziyaret günü | 0.0019 |
| 108 | `act_gap_med` | act_dd | act: boşluklar | ardışık aktif günler arası boşlukların medyanı | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0019 |
| 109 | `visit_gap_std` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) standart sapması | page_visit | 2'den az ziyaret günü | 0.0019 |
| 110 | `act_dec7_visit` | act_dd | act: sönümlenen sayımlar | sayfa ziyareti olaylarının yarı ömrü 7 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sayfa ziyareti olayı olmayan aktif kullanıcıda 0) | 0.0019 |
| 111 | `p_svd08` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 9. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0018 |
| 112 | `visit_rows` | base | base: sayımlar | (gün, URL) ziyaret satırı sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0018 |
| 113 | `act_mom_2v28` | act_dd | act: momentum | son 2 gündeki günlük olay hızı / hemen önceki 28 günün günlük hızı (yumuşatılmış oran) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0018 |
| 114 | `p_svd09` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 10. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0017 |
| 115 | `act_ev_w3` | act_dd | act: pencereler | son 3 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0016 |
| 116 | `visit_rec_minus_gap` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün − medyan boşluk | page_visit | 2'den az ziyaret günü | 0.0016 |
| 117 | `act_dec7_add` | act_dd | act: sönümlenen sayımlar | sepete ekleme olaylarının yarı ömrü 7 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sepete ekleme olayı olmayan aktif kullanıcıda 0) | 0.0016 |
| 118 | `visit_gap_mean` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) ortalaması | page_visit | 2'den az ziyaret günü | 0.0016 |
| 119 | `visit_overdue_med` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün / ziyaret günleri arası medyan boşluk | page_visit | 2'den az ziyaret günü | 0.0016 |
| 120 | `visit_days` | base | base: recency/frekans | sayfa ziyareti yapılan farklı gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0015 |
| 121 | `visit_url_buyday_mean_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'lerin ortalama aynı gün alım oranı | page_visit + product_buy (tekil) | son 7 günde ziyaret yok | 0.0015 |
| 122 | `act_mix_search` | act_dd | act: olay karışımı | tüm olayların içinde arama payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0014 |
| 123 | `s_q_buyday_mean` | search_raw | search: sorgu LOO istatistikleri | sorgu kodlarının ortalama aynı gün alım oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0014 |
| 124 | `act_mom_4v28` | act_dd | act: momentum | son 4 gündeki günlük olay hızı / hemen önceki 28 günün günlük hızı (yumuşatılmış oran) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0014 |
| 125 | `act_mom_7v28` | act_dd | act: momentum | son 7 gündeki günlük olay hızı / hemen önceki 28 günün günlük hızı (yumuşatılmış oran) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0014 |
| 126 | `visit_url_buyday_max_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'ler arasında en yüksek aynı gün alım oranı | page_visit + product_buy (tekil) | son 7 günde ziyaret yok | 0.0014 |
| 127 | `visit_mom_2v28` | visit | visit: momentum | son 2 gündeki günlük ziyaret hızı / önceki 28 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0014 |
| 128 | `visit_n` | base | base: sayımlar | tüm dönemde toplam sayfa görüntüleme (page_visit_count toplamı) | page_visit | yok (sayım; olay yoksa 0) | 0.0014 |
| 129 | `search_first` | base | base: recency/frekans | ilk arama olayından cutoff'a kadar geçen gün | search_query | kullanıcının hiç arama olayı yok | 0.0014 |
| 130 | `s_q_lpop_mean` | search_raw | search: sorgu LOO istatistikleri | sorgu kodlarının ortalama log LOO popülerliği (aynı kodu arayan DİĞER kullanıcı sayısı) | search_query + query_vectors | varsayılan olmayan arama yok | 0.0013 |
| 131 | `s_nd_diversity` | search_raw | search: tekrar/çeşitlilik | farklı sorgu kodu / varsayılan olmayan arama sayısı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0013 |
| 132 | `act_ev_w2` | act_dd | act: pencereler | son 2 günde toplam olay sayısı (ziyaret: page_visit_count) | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0013 |
| 133 | `act_mix_buy_w28` | act_dd | act: olay karışımı | son 28 gündeki olayların içinde satın alma payı | tüm event tabloları (buy/add/remove/search tekil) | ilgili dönemde hiç olay yok | 0.0013 |
| 134 | `act_dec28_visit` | act_dd | act: sönümlenen sayımlar | sayfa ziyareti olaylarının yarı ömrü 28 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sayfa ziyareti olayı olmayan aktif kullanıcıda 0) | 0.0013 |
| 135 | `p_sku_trend_max_w14` | prod | prod: popülerlik/trend | aynı trendin en büyüğü | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | son 14 günde alım/sepet yok | 0.0012 |
| 136 | `visit_cnt_last_day` | visit | visit: yoğunluk | son ziyaret günündeki sayfa görüntüleme | page_visit | hiç ziyaret yok | 0.0012 |
| 137 | `act_mom_14v42` | act_dd | act: momentum | son 14 gündeki günlük olay hızı / hemen önceki 42 günün günlük hızı (yumuşatılmış oran) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0012 |
| 138 | `visit_mom_7v28` | visit | visit: momentum | son 7 gündeki günlük ziyaret hızı / önceki 28 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0012 |
| 139 | `act_dec3_search` | act_dd | act: sönümlenen sayımlar | arama olaylarının yarı ömrü 3 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç arama olayı olmayan aktif kullanıcıda 0) | 0.0012 |
| 140 | `act_gap_last` | act_dd | act: boşluklar | ardışık aktif günler arası boşlukların en son değeri | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0012 |
| 141 | `act_days_w4` | act_dd | act: pencereler | son 4 günde herhangi bir olay olan farklı gün sayısı | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0011 |
| 142 | `p_cat_trend_mean_w14` | prod | prod: popülerlik/trend | son 14 günde etkileşilen kategorilerin ortalama trendi (LOO) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | son 14 günde alım/sepet yok | 0.0011 |
| 143 | `visit_cnt_w1` | visit | visit: pencereler | son 1 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0011 |
| 144 | `act_days_w3` | act_dd | act: pencereler | son 3 günde herhangi bir olay olan farklı gün sayısı | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0011 |
| 145 | `s_requery_share` | search_raw | search: tekrar/çeşitlilik | birden fazla günde tekrar edilen sorguların payı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0011 |
| 146 | `p_sku_trend_mean_w14` | prod | prod: popülerlik/trend | son 14 günde etkileşilen ürünlerin ortalama trendi (son 7 gün / önceki 28 günün haftalık ortalaması, LOO) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | son 14 günde alım/sepet yok | 0.0011 |
| 147 | `s_q_lpop_last` | search_raw | search: sorgu LOO istatistikleri | son sorgu kodunun log LOO popülerliği | search_query + query_vectors | varsayılan olmayan arama yok | 0.0011 |
| 148 | `visit_mom_4v28` | visit | visit: momentum | son 4 gündeki günlük ziyaret hızı / önceki 28 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0011 |
| 149 | `act_weekend_share` | act_dd | act: haftanın günü | aktif günlerin hafta sonuna (Cmt/Paz) düşen payı | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0011 |
| 150 | `act_dec7_search` | act_dd | act: sönümlenen sayımlar | arama olaylarının yarı ömrü 7 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç arama olayı olmayan aktif kullanıcıda 0) | 0.0010 |
| 151 | `visit_days_w56` | visit | visit: pencereler | son 56 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0010 |
| 152 | `visit_cnt_w14` | visit | visit: pencereler | son 14 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0010 |
| 153 | `p_sku_personal_share` | prod | prod: popülerlik/trend | başka kimsenin almadığı/eklemediği ürünlerin payı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet yok | 0.0010 |
| 154 | `remove_n` | base | base: sayımlar | tüm dönemde (140 gün) sepetten çıkarma satır sayısı (ham) | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0009 |
| 155 | `act_sunday_share` | act_dd | act: haftanın günü | aktif günlerin pazara düşen payı | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0009 |
| 156 | `add_n` | base | base: sayımlar | tüm dönemde (140 gün) sepete ekleme satır sayısı (ham) | add_to_cart | yok (sayım; olay yoksa 0) | 0.0009 |
| 157 | `visit_gap_last` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) son değeri (son iki ziyaret günü arası) | page_visit | 2'den az ziyaret günü | 0.0009 |
| 158 | `act_dec3_remove` | act_dd | act: sönümlenen sayımlar | sepetten çıkarma olaylarının yarı ömrü 3 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sepetten çıkarma olayı olmayan aktif kullanıcıda 0) | 0.0009 |
| 159 | `act_dec28_remove` | act_dd | act: sönümlenen sayımlar | sepetten çıkarma olaylarının yarı ömrü 28 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sepetten çıkarma olayı olmayan aktif kullanıcıda 0) | 0.0009 |
| 160 | `visit_n_w28` | base | base: sayımlar | son 28 günde toplam sayfa görüntüleme (page_visit_count toplamı) | page_visit | yok (sayım; olay yoksa 0) | 0.0009 |
| 161 | `add_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) sepete ekleme satır sayısı (aynı gün tekrarları silinmiş) | add_to_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0009 |
| 162 | `p_name_ham_max_last5` | prod | prod: ad kodu benzerliği | aynı çiftler arasında en yüksek Hamming benzerliği | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | 2'den az farklı ürün | 0.0009 |
| 163 | `act_dec7_remove` | act_dd | act: sönümlenen sayımlar | sepetten çıkarma olaylarının yarı ömrü 7 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç sepetten çıkarma olayı olmayan aktif kullanıcıda 0) | 0.0009 |
| 164 | `s_max_repeat` | search_raw | search: tekrar/çeşitlilik | aynı sorgu kodunun en çok tekrar sayısı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0009 |
| 165 | `p_fast_cat_share` | prod | prod: kategori tekrar döngüsü | alım günlerinin, döngüsü ≤ 21 gün olan (hızlı tekrar edilen) kategorilerdeki payı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0009 |
| 166 | `visit_gap_med` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) medyanı | page_visit | 2'den az ziyaret günü | 0.0008 |
| 167 | `act_mom_days_7v28` | act_dd | act: momentum | son 7 gündeki günlük aktif gün hızı / hemen önceki 28 günün günlük hızı (yumuşatılmış oran) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0008 |
| 168 | `search_n_w7` | base | base: sayımlar | son 7 günde arama satır sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0008 |
| 169 | `s_q_personal_share` | search_raw | search: sorgu LOO istatistikleri | başka kimsenin aramadığı kodların payı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0008 |
| 170 | `act_dec28_search` | act_dd | act: sönümlenen sayımlar | arama olaylarının yarı ömrü 28 gün olan üstel ağırlıklı toplamı (dün = 1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok (hiç arama olayı olmayan aktif kullanıcıda 0) | 0.0008 |
| 171 | `visit_urls_w56` | visit | visit: pencereler | son 56 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0007 |
| 172 | `s_ham_mean_last5` | search_raw | search: Hamming tutarlılığı | son 5 farklı sorgu kodu arasındaki ortalama Hamming benzerliği (0–16) | search_query + query_vectors | 2'den az farklı sorgu | 0.0007 |
| 173 | `search_days` | base | base: recency/frekans | arama yapılan farklı gün sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0007 |
| 174 | `visit_days_w14` | visit | visit: pencereler | son 14 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0007 |
| 175 | `visit_cnt_w28` | visit | visit: pencereler | son 28 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0007 |
| 176 | `s_days_w28` | search_raw | search: pencereler | son 28 günde arama yapılan gün sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0006 |
| 177 | `visit_n_w7` | base | base: sayımlar | son 7 günde toplam sayfa görüntüleme (page_visit_count toplamı) | page_visit | yok (sayım; olay yoksa 0) | 0.0006 |
| 178 | `visit_cnt_w56` | visit | visit: pencereler | son 56 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0006 |
| 179 | `visit_cnt_w4` | visit | visit: pencereler | son 4 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0006 |
| 180 | `act_breadth_w7` | act_dd | act: genişlik | son 7 günde kullanılan farklı olay türü sayısı | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0005 |
| 181 | `add_n_dd_w28` | base | base: sayımlar | son 28 günde sepete ekleme satır sayısı (aynı gün tekrarları silinmiş) | add_to_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0005 |
| 182 | `remove_days` | base | base: recency/frekans | sepetten çıkarma yapılan farklı gün sayısı | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0005 |
| 183 | `visit_cnt_w7` | visit | visit: pencereler | son 7 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0005 |
| 184 | `act_gap_min` | act_dd | act: boşluklar | ardışık aktif günler arası boşlukların en küçüğü | tüm event tabloları (buy/add/remove/search tekil) | 2'den az aktif gün | 0.0005 |
| 185 | `act_breadth_w28` | act_dd | act: genişlik | son 28 günde kullanılan farklı olay türü sayısı | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0005 |
| 186 | `visit_cnt_w3` | visit | visit: pencereler | son 3 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0005 |
| 187 | `add_n_w7` | base | base: sayımlar | son 7 günde sepete ekleme satır sayısı (ham) | add_to_cart | yok (sayım; olay yoksa 0) | 0.0005 |
| 188 | `remove_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) sepetten çıkarma satır sayısı (aynı gün tekrarları silinmiş) | remove_from_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0004 |
| 189 | `act_streak_max` | act_dd | act: seriler | en uzun ardışık aktif gün serisi | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0004 |
| 190 | `visit_cnt_w2` | visit | visit: pencereler | son 2 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0004 |
| 191 | `search_n_w28` | base | base: sayımlar | son 28 günde arama satır sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0004 |
| 192 | `s_n_w7` | search_raw | search: pencereler | son 7 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0004 |
| 193 | `s_n_w56` | search_raw | search: pencereler | son 56 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0004 |
| 194 | `act_days_w2` | act_dd | act: pencereler | son 2 günde herhangi bir olay olan farklı gün sayısı | tüm event tabloları (buy/add/remove/search tekil) | yok (sayım; olay yoksa 0) | 0.0004 |
| 195 | `s_ham_max_last5` | search_raw | search: Hamming tutarlılığı | aynı çiftler arasında en yüksek Hamming benzerliği | search_query + query_vectors | 2'den az farklı sorgu | 0.0004 |
| 196 | `add_n_dd_w7` | base | base: sayımlar | son 7 günde sepete ekleme satır sayısı (aynı gün tekrarları silinmiş) | add_to_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0004 |
| 197 | `search_n` | base | base: sayımlar | tüm dönemde (140 gün) arama satır sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0003 |
| 198 | `visit_gap_min` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) en küçüğü | page_visit | 2'den az ziyaret günü | 0.0003 |
| 199 | `remove_n_w28` | base | base: sayımlar | son 28 günde sepetten çıkarma satır sayısı (ham) | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0003 |
| 200 | `s_ham_last2` | search_raw | search: Hamming tutarlılığı | son iki farklı sorgu arasındaki Hamming benzerliği | search_query + query_vectors | 2'den az farklı sorgu | 0.0003 |
| 201 | `visit_urls_w28` | visit | visit: pencereler | son 28 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0003 |
| 202 | `visit_urls_w3` | visit | visit: pencereler | son 3 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0003 |
| 203 | `visit_urls_w14` | visit | visit: pencereler | son 14 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0003 |
| 204 | `s_n_w2` | search_raw | search: pencereler | son 2 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0003 |
| 205 | `s_n_w1` | search_raw | search: pencereler | son 1 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0003 |
| 206 | `s_n_w4` | search_raw | search: pencereler | son 4 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0003 |
| 207 | `s_n_w28` | search_raw | search: pencereler | son 28 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0003 |
| 208 | `s_q_buyday_max_w7` | search_raw | search: sorgu LOO istatistikleri | son 7 gündeki sorgular arasında en yüksek aynı gün alım oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | son 7 günde arama yok | 0.0003 |
| 209 | `s_nd_distinct_w140` | search_raw | search: pencereler | son 140 günde farklı (varsayılan olmayan) sorgu kodu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0002 |
| 210 | `s_days_w7` | search_raw | search: pencereler | son 7 günde arama yapılan gün sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0002 |
| 211 | `add_n_w28` | base | base: sayımlar | son 28 günde sepete ekleme satır sayısı (ham) | add_to_cart | yok (sayım; olay yoksa 0) | 0.0002 |
| 212 | `search_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) arama satır sayısı (aynı gün tekrarları silinmiş) | search_query (tekil) | yok (sayım; olay yoksa 0) | 0.0002 |
| 213 | `s_n_w14` | search_raw | search: pencereler | son 14 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0002 |
| 214 | `buy_n_w28` | base | base: sayımlar | son 28 günde satın alma satır sayısı (ham) | product_buy | yok (sayım; olay yoksa 0) | 0.0002 |
| 215 | `s_q_addday_max_w7` | search_raw | search: sorgu LOO istatistikleri | son 7 gündeki sorgular arasında en yüksek aynı gün sepete ekleme oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | son 7 günde arama yok | 0.0002 |
| 216 | `visit_days_w7` | visit | visit: pencereler | son 7 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0002 |
| 217 | `visit_urls_w1` | visit | visit: pencereler | son 1 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0002 |
| 218 | `visit_urls_w7` | visit | visit: pencereler | son 7 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0002 |
| 219 | `visit_days_w2` | visit | visit: pencereler | son 2 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0001 |
| 220 | `s_nd_n_w28` | search_raw | search: pencereler | son 28 günde varsayılan olmayan sorgu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0001 |
| 221 | `act_streak_cur` | act_dd | act: seriler | en son ardışık aktif gün serisinin uzunluğu | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0001 |
| 222 | `search_n_dd_w28` | base | base: sayımlar | son 28 günde arama satır sayısı (aynı gün tekrarları silinmiş) | search_query (tekil) | yok (sayım; olay yoksa 0) | 0.0001 |
| 223 | `act_active_last_day` | act_dd | act: seriler | 2022-11-09'da aktif mi (0/1) | tüm event tabloları (buy/add/remove/search tekil) | kullanıcının hiç olayı yok | 0.0001 |
| 224 | `visit_urls_w2` | visit | visit: pencereler | son 2 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0001 |
| 225 | `visit_days_w4` | visit | visit: pencereler | son 4 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0001 |
| 226 | `visit_urls_w4` | visit | visit: pencereler | son 4 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0001 |
| 227 | `visit_days_w3` | visit | visit: pencereler | son 3 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0001 |
| 228 | `remove_n_dd_w28` | base | base: sayımlar | son 28 günde sepetten çıkarma satır sayısı (aynı gün tekrarları silinmiş) | remove_from_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0001 |
| 229 | `buy_n_dd_w28` | base | base: sayımlar | son 28 günde satın alma satır sayısı (aynı gün tekrarları silinmiş) | product_buy (tekil) | yok (sayım; olay yoksa 0) | 0.0001 |
| 230 | `s_nd_distinct_w28` | search_raw | search: pencereler | son 28 günde farklı (varsayılan olmayan) sorgu kodu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0001 |
| 231 | `buy_n_w7` | base | base: sayımlar | son 7 günde satın alma satır sayısı (ham) | product_buy | yok (sayım; olay yoksa 0) | 0.0001 |
| 232 | `s_nd_n_w7` | search_raw | search: pencereler | son 7 günde varsayılan olmayan sorgu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0001 |
| 233 | `remove_n_w7` | base | base: sayımlar | son 7 günde sepetten çıkarma satır sayısı (ham) | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0000 |
| 234 | `remove_n_dd_w7` | base | base: sayımlar | son 7 günde sepetten çıkarma satır sayısı (aynı gün tekrarları silinmiş) | remove_from_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0000 |
| 235 | `search_n_dd_w7` | base | base: sayımlar | son 7 günde arama satır sayısı (aynı gün tekrarları silinmiş) | search_query (tekil) | yok (sayım; olay yoksa 0) | 0.0000 |
| 236 | `buy_n_dd_w7` | base | base: sayımlar | son 7 günde satın alma satır sayısı (aynı gün tekrarları silinmiş) | product_buy (tekil) | yok (sayım; olay yoksa 0) | 0.0000 |
| 237 | `s_nd_distinct_w7` | search_raw | search: pencereler | son 7 günde farklı (varsayılan olmayan) sorgu kodu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0000 |
| 238 | `has_purchase_history` | base | base: segment | geçmişte en az bir satın alma var mı (0/1) | product_buy | yok | 0.0000 |

## Tuned LightGBM ile yeniden tarama ve dondurma (WP-02)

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

