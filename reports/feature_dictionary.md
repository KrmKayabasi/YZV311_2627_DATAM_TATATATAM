# Feature dictionary — reference `A_d_p3_r_search_raw_3s`

Current accepted set: base, visit, prod, search_raw (173 features; dev OOF 3-seed mean 0.78464). Gain = LightGBM split gain, normalised per model, averaged over 5 folds and 3 seeds (fold_s42/7/2024); rank 1 = largest. dbt / 'gün' = days before the cutoff T0 = 2022-11-10 (1 = 2022-11-09). LOO = leave-one-user-out (the user's own events are excluded from the id statistic), smoothed towards the global rate with m pseudo-observations. All features use only events before T0 and no labels (tests/test_leakage.py).

| # gain | Sütun | Aile | Alt grup | Açıklama | Kaynak tablo(lar) | NaN anlamı | Gain payı |
|---|---|---|---|---|---|---|---|
| 1 | `any_rec` | base | base: genel aktivite | herhangi bir olaydan bu yana geçen gün | tüm event tabloları | yok (her kullanıcının en az bir olayı var) | 0.2324 |
| 2 | `buy_days` | base | base: recency/frekans | satın alma yapılan farklı gün sayısı | product_buy | yok (sayım; olay yoksa 0) | 0.0850 |
| 3 | `visit_rec2` | visit | visit: boşluklar | sondan ikinci ziyaret gününden bu yana geçen gün | page_visit | 2'den az ziyaret günü | 0.0597 |
| 4 | `visit_days_w28` | visit | visit: pencereler | son 28 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0290 |
| 5 | `visit_url_addday_max` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'ler arasında en yüksek 'aynı gün sepete ekleme oranı' (LOO, yumuşatılmış) | page_visit + add_to_cart (tekil) | hiç ziyaret yok | 0.0287 |
| 6 | `p_cat_entropy` | prod | prod: çeşitlilik | etkileşimlerin kategori dağılımının entropisi | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0227 |
| 7 | `visit_rec` | base | base: recency/frekans | son sayfa ziyareti olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | page_visit | kullanıcının hiç sayfa ziyareti olayı yok | 0.0192 |
| 8 | `visit_url_buyday_max` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'ler arasında en yüksek 'aynı gün alım oranı' (diğer kullanıcıların o URL'yi ziyaret ettiği günlerin aynı gün alım yapılan payı; m=20 ile yumuşatılmış) | page_visit + product_buy (tekil) | hiç ziyaret yok | 0.0164 |
| 9 | `add_rec` | base | base: recency/frekans | son sepete ekleme olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | add_to_cart | kullanıcının hiç sepete ekleme olayı yok | 0.0151 |
| 10 | `buy_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) satın alma satır sayısı (aynı gün tekrarları silinmiş) | product_buy (tekil) | yok (sayım; olay yoksa 0) | 0.0138 |
| 11 | `p_top_cat_share` | prod | prod: çeşitlilik | en sık kategorinin etkileşim payı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0125 |
| 12 | `buy_price_mean` | base | base: fiyat | satın alınan ürünlerin ortalama fiyat bucket'ı (0–99) | product_buy + product_properties | hiç satın alma yok | 0.0117 |
| 13 | `visit_rec_minus_gap` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün − medyan boşluk | page_visit | 2'den az ziyaret günü | 0.0113 |
| 14 | `s_default_rec` | search_raw | search: varsayılan sorgu | son varsayılan aramadan bu yana gün | search_query + query_vectors | varsayılan arama yok | 0.0112 |
| 15 | `p_cat_repeat_rate_max` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin en yüksek LOO tekrar alım oranı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0098 |
| 16 | `visit_overdue_mean` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün / ortalama boşluk | page_visit | 2'den az ziyaret günü | 0.0094 |
| 17 | `remove_rec` | base | base: recency/frekans | son sepetten çıkarma olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | remove_from_cart | kullanıcının hiç sepetten çıkarma olayı yok | 0.0092 |
| 18 | `p_cat_overdue_min` | prod | prod: kategori tekrar döngüsü | kullanıcının aldığı kategoriler arasında min(kategoride son alımdan bu yana gün / kategorinin LOO tekrar alım döngüsü) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0090 |
| 19 | `any_n_w7` | base | base: genel aktivite | son 7 gündeki toplam olay satırı | tüm event tabloları | yok (sayım; olay yoksa 0) | 0.0087 |
| 20 | `act_days` | base | base: genel aktivite | herhangi bir olay olan farklı gün sayısı | tüm event tabloları | yok (sayım; olay yoksa 0) | 0.0087 |
| 21 | `s_default_share` | search_raw | search: varsayılan sorgu | aramalar içinde varsayılan sorgunun payı | search_query + query_vectors | hiç arama yok | 0.0085 |
| 22 | `any_first` | base | base: genel aktivite | ilk olaydan bu yana geçen gün (kıdem) | tüm event tabloları | yok | 0.0080 |
| 23 | `p_main_cat_repeat_rate` | prod | prod: kategori tekrar döngüsü | ana kategorinin LOO tekrar alım oranı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0077 |
| 24 | `visit_gap_max` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) en büyüğü | page_visit | 2'den az ziyaret günü | 0.0077 |
| 25 | `p_cat_overdue_closest1` | prod | prod: kategori tekrar döngüsü | bu oranın 1'e (döngünün dolduğu ana) en yakın değeri |oran − 1| | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0076 |
| 26 | `remove_first` | base | base: recency/frekans | ilk sepetten çıkarma olayından cutoff'a kadar geçen gün | remove_from_cart | kullanıcının hiç sepetten çıkarma olayı yok | 0.0073 |
| 27 | `visit_url_lpop_mean` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'lerin ortalama log(1+popülerlik); popülerlik = URL'yi ziyaret eden DİĞER kullanıcı sayısı | page_visit | hiç ziyaret yok | 0.0072 |
| 28 | `visit_url_hi_buyday_rec` | visit | visit: URL LOO istatistikleri | aynı gün alım oranı ≥ 0.5 olan bir URL'nin son ziyaretinden bu yana geçen gün ('yüksek niyetli sayfa' recency'si) | page_visit + product_buy (tekil) | böyle bir URL hiç ziyaret edilmedi | 0.0068 |
| 29 | `search_rec` | base | base: recency/frekans | son arama olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | search_query | kullanıcının hiç arama olayı yok | 0.0065 |
| 30 | `add_first` | base | base: recency/frekans | ilk sepete ekleme olayından cutoff'a kadar geçen gün | add_to_cart | kullanıcının hiç sepete ekleme olayı yok | 0.0064 |
| 31 | `p_svd03` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 4. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0064 |
| 32 | `visit_url_popular_share` | visit | visit: URL LOO istatistikleri | ≥ 1000 başka kullanıcının ziyaret ettiği URL'lerin payı | page_visit | hiç ziyaret yok | 0.0063 |
| 33 | `p_main_cat_overdue` | prod | prod: kategori tekrar döngüsü | ana kategoride son alımdan bu yana gün / döngü | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0062 |
| 34 | `p_cat_repeat_rate_mean` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin ortalama LOO tekrar alım oranı (kategoriyi alan DİĞER kullanıcıların ≥2 günde alma payı) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0059 |
| 35 | `s_nd_first` | search_raw | search: varsayılan sorgu | ilk varsayılan olmayan aramadan bu yana gün | search_query + query_vectors | varsayılan olmayan arama yok | 0.0059 |
| 36 | `buy_rec` | base | base: recency/frekans | son satın alma olayından cutoff'a kadar geçen gün (1 = 2022-11-09) | product_buy | kullanıcının hiç satın alma olayı yok | 0.0058 |
| 37 | `visit_url_lpop_mean_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'lerin ortalama log popülerliği | page_visit | son 7 günde ziyaret yok | 0.0058 |
| 38 | `visit_url_buyday_wmean` | visit | visit: URL LOO istatistikleri | sayfa görüntülemeyle ağırlıklı ortalama aynı gün alım oranı | page_visit + product_buy (tekil) | hiç ziyaret yok | 0.0057 |
| 39 | `visit_url_buyday_max_w28` | visit | visit: URL LOO istatistikleri | son 28 günde ziyaret edilen URL'ler arasında en yüksek aynı gün alım oranı | page_visit + product_buy (tekil) | son 28 günde ziyaret yok | 0.0053 |
| 40 | `buy_skus` | base | base: sayımlar | satın alınan farklı ürün sayısı | product_buy | yok (sayım; olay yoksa 0) | 0.0053 |
| 41 | `p_cat_cycle_min` | prod | prod: kategori tekrar döngüsü | alınan kategorilerin en kısa LOO tekrar alım döngüsü (gün) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0052 |
| 42 | `visit_gap_cv` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) değişim katsayısı (std/ortalama) | page_visit | 2'den az ziyaret günü | 0.0052 |
| 43 | `visit_url_personal_share` | visit | visit: URL LOO istatistikleri | başka hiç kimsenin ziyaret etmediği URL'lerin payı | page_visit | hiç ziyaret yok | 0.0049 |
| 44 | `p_main_cat_cycle` | prod | prod: kategori tekrar döngüsü | ana kategorinin (en çok alım günü olan) LOO tekrar döngüsü | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0049 |
| 45 | `buy_first` | base | base: recency/frekans | ilk satın alma olayından cutoff'a kadar geçen gün | product_buy | kullanıcının hiç satın alma olayı yok | 0.0047 |
| 46 | `visit_first` | base | base: recency/frekans | ilk sayfa ziyareti olayından cutoff'a kadar geçen gün | page_visit | kullanıcının hiç sayfa ziyareti olayı yok | 0.0045 |
| 47 | `visit_gap_std` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) standart sapması | page_visit | 2'den az ziyaret günü | 0.0045 |
| 48 | `p_sku_lpop_mean` | prod | prod: popülerlik/trend | alınan/sepete eklenen ürünlerin ortalama log LOO popülerliği | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet yok | 0.0045 |
| 49 | `p_svd06` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 7. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0045 |
| 50 | `visit_cnt_per_day` | visit | visit: yoğunluk | aktif ziyaret günü başına ortalama sayfa görüntüleme | page_visit | hiç ziyaret yok | 0.0045 |
| 51 | `visit_url_addday_mean` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'lerin ortalama aynı gün sepete ekleme oranı | page_visit + add_to_cart (tekil) | hiç ziyaret yok | 0.0043 |
| 52 | `s_nd_rec` | search_raw | search: varsayılan sorgu | son varsayılan olmayan aramadan bu yana gün | search_query + query_vectors | varsayılan olmayan arama yok | 0.0042 |
| 53 | `s_q_addday_max` | search_raw | search: sorgu LOO istatistikleri | sorgu kodları arasında en yüksek aynı gün sepete ekleme oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0042 |
| 54 | `p_svd04` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 5. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0040 |
| 55 | `visit_url_addday_max_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'ler arasında en yüksek aynı gün sepete ekleme oranı | page_visit + add_to_cart (tekil) | son 7 günde ziyaret yok | 0.0039 |
| 56 | `visit_url_buyday_mean` | visit | visit: URL LOO istatistikleri | ziyaret edilen URL'lerin ortalama aynı gün alım oranı | page_visit + product_buy (tekil) | hiç ziyaret yok | 0.0039 |
| 57 | `visit_urls_per_day` | visit | visit: yoğunluk | aktif gün başına ortalama farklı URL | page_visit | hiç ziyaret yok | 0.0039 |
| 58 | `p_svd07` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 8. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0039 |
| 59 | `p_svd05` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 6. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0039 |
| 60 | `visit_overdue_med` | visit | visit: boşluklar | son ziyaretten bu yana geçen gün / ziyaret günleri arası medyan boşluk | page_visit | 2'den az ziyaret günü | 0.0039 |
| 61 | `p_svd11` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 12. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0038 |
| 62 | `p_svd10` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 11. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0038 |
| 63 | `visit_days_w56` | visit | visit: pencereler | son 56 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0037 |
| 64 | `p_svd02` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 3. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0036 |
| 65 | `visit_gap_mean` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) ortalaması | page_visit | 2'den az ziyaret günü | 0.0036 |
| 66 | `visit_cnt_w14` | visit | visit: pencereler | son 14 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0036 |
| 67 | `p_name_ham_mean_last5` | prod | prod: ad kodu benzerliği | son 5 farklı ürünün ad kodları (PQ) arasındaki ortalama Hamming benzerliği (eşit pozisyon sayısı, 0–16) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | 2'den az farklı ürün | 0.0035 |
| 68 | `p_svd00` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 1. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0035 |
| 69 | `s_q_addday_mean` | search_raw | search: sorgu LOO istatistikleri | ortalama aynı gün sepete ekleme oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0034 |
| 70 | `visit_n_w28` | base | base: sayımlar | son 28 günde toplam sayfa görüntüleme (page_visit_count toplamı) | page_visit | yok (sayım; olay yoksa 0) | 0.0033 |
| 71 | `visit_cnt_max_day` | visit | visit: yoğunluk | tek günde en yüksek sayfa görüntüleme | page_visit | hiç ziyaret yok | 0.0031 |
| 72 | `visit_mom_14v42` | visit | visit: momentum | son 14 gündeki günlük ziyaret hızı / önceki 42 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0031 |
| 73 | `search_first` | base | base: recency/frekans | ilk arama olayından cutoff'a kadar geçen gün | search_query | kullanıcının hiç arama olayı yok | 0.0030 |
| 74 | `s_q_buyday_max` | search_raw | search: sorgu LOO istatistikleri | sorgu kodları arasında en yüksek aynı gün alım oranı (LOO, yumuşatılmış) | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0030 |
| 75 | `p_svd09` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 10. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0030 |
| 76 | `p_svd01` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 2. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0029 |
| 77 | `visit_url_hi_addday_rec` | visit | visit: URL LOO istatistikleri | aynı gün sepete ekleme oranı ≥ 0.5 olan bir URL'nin son ziyaretinden bu yana geçen gün | page_visit + add_to_cart (tekil) | böyle bir URL hiç ziyaret edilmedi | 0.0029 |
| 78 | `p_svd08` | prod | prod: kategori SVD | kullanıcı × kategori TF-IDF matrisinin (alım+sepet+çıkarma, tekil) 9. SVD bileşeni (12 bileşen) | product_buy, add_to_cart, remove_from_cart (tekil) + product_properties | hiç alım/sepet/çıkarma yok | 0.0028 |
| 79 | `visit_n` | base | base: sayımlar | tüm dönemde toplam sayfa görüntüleme (page_visit_count toplamı) | page_visit | yok (sayım; olay yoksa 0) | 0.0028 |
| 80 | `visit_cnt_w1` | visit | visit: pencereler | son 1 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0027 |
| 81 | `s_q_buyday_mean` | search_raw | search: sorgu LOO istatistikleri | sorgu kodlarının ortalama aynı gün alım oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | varsayılan olmayan arama yok | 0.0026 |
| 82 | `add_n_dd_w28` | base | base: sayımlar | son 28 günde sepete ekleme satır sayısı (aynı gün tekrarları silinmiş) | add_to_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0026 |
| 83 | `p_cats` | prod | prod: çeşitlilik | etkileşilen (alım/sepet/çıkarma) farklı kategori sayısı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | yok (sayım; olay yoksa 0) | 0.0024 |
| 84 | `visit_gap_last` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) son değeri (son iki ziyaret günü arası) | page_visit | 2'den az ziyaret günü | 0.0023 |
| 85 | `visit_mom_2v28` | visit | visit: momentum | son 2 gündeki günlük ziyaret hızı / önceki 28 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0022 |
| 86 | `visit_urls` | base | base: sayımlar | ziyaret edilen farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0022 |
| 87 | `visit_gap_med` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) medyanı | page_visit | 2'den az ziyaret günü | 0.0022 |
| 88 | `s_nd_diversity` | search_raw | search: tekrar/çeşitlilik | farklı sorgu kodu / varsayılan olmayan arama sayısı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0021 |
| 89 | `visit_days_w14` | visit | visit: pencereler | son 14 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0021 |
| 90 | `s_q_lpop_mean` | search_raw | search: sorgu LOO istatistikleri | sorgu kodlarının ortalama log LOO popülerliği (aynı kodu arayan DİĞER kullanıcı sayısı) | search_query + query_vectors | varsayılan olmayan arama yok | 0.0021 |
| 91 | `visit_cnt_last_day` | visit | visit: yoğunluk | son ziyaret günündeki sayfa görüntüleme | page_visit | hiç ziyaret yok | 0.0020 |
| 92 | `visit_url_buyday_mean_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'lerin ortalama aynı gün alım oranı | page_visit + product_buy (tekil) | son 7 günde ziyaret yok | 0.0020 |
| 93 | `add_days` | base | base: recency/frekans | sepete ekleme yapılan farklı gün sayısı | add_to_cart | yok (sayım; olay yoksa 0) | 0.0020 |
| 94 | `visit_mom_4v28` | visit | visit: momentum | son 4 gündeki günlük ziyaret hızı / önceki 28 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0019 |
| 95 | `p_cat_trend_mean_w14` | prod | prod: popülerlik/trend | son 14 günde etkileşilen kategorilerin ortalama trendi (LOO) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | son 14 günde alım/sepet yok | 0.0019 |
| 96 | `visit_n_w7` | base | base: sayımlar | son 7 günde toplam sayfa görüntüleme (page_visit_count toplamı) | page_visit | yok (sayım; olay yoksa 0) | 0.0019 |
| 97 | `visit_rows` | base | base: sayımlar | (gün, URL) ziyaret satırı sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0019 |
| 98 | `visit_mom_7v28` | visit | visit: momentum | son 7 gündeki günlük ziyaret hızı / önceki 28 günün günlük hızı (yumuşatılmış oran) | page_visit | yok | 0.0019 |
| 99 | `visit_cnt_w4` | visit | visit: pencereler | son 4 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0019 |
| 100 | `p_sku_trend_max_w14` | prod | prod: popülerlik/trend | aynı trendin en büyüğü | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | son 14 günde alım/sepet yok | 0.0018 |
| 101 | `visit_cnt_w56` | visit | visit: pencereler | son 56 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0018 |
| 102 | `visit_url_buyday_max_w7` | visit | visit: URL LOO istatistikleri | son 7 günde ziyaret edilen URL'ler arasında en yüksek aynı gün alım oranı | page_visit + product_buy (tekil) | son 7 günde ziyaret yok | 0.0018 |
| 103 | `visit_days` | base | base: recency/frekans | sayfa ziyareti yapılan farklı gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0017 |
| 104 | `add_n` | base | base: sayımlar | tüm dönemde (140 gün) sepete ekleme satır sayısı (ham) | add_to_cart | yok (sayım; olay yoksa 0) | 0.0017 |
| 105 | `visit_cnt_w2` | visit | visit: pencereler | son 2 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0016 |
| 106 | `s_max_repeat` | search_raw | search: tekrar/çeşitlilik | aynı sorgu kodunun en çok tekrar sayısı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0015 |
| 107 | `p_sku_personal_share` | prod | prod: popülerlik/trend | başka kimsenin almadığı/eklemediği ürünlerin payı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım/sepet yok | 0.0015 |
| 108 | `p_sku_trend_mean_w14` | prod | prod: popülerlik/trend | son 14 günde etkileşilen ürünlerin ortalama trendi (son 7 gün / önceki 28 günün haftalık ortalaması, LOO) | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | son 14 günde alım/sepet yok | 0.0015 |
| 109 | `s_q_lpop_last` | search_raw | search: sorgu LOO istatistikleri | son sorgu kodunun log LOO popülerliği | search_query + query_vectors | varsayılan olmayan arama yok | 0.0015 |
| 110 | `p_name_ham_max_last5` | prod | prod: ad kodu benzerliği | aynı çiftler arasında en yüksek Hamming benzerliği | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | 2'den az farklı ürün | 0.0015 |
| 111 | `s_ham_mean_last5` | search_raw | search: Hamming tutarlılığı | son 5 farklı sorgu kodu arasındaki ortalama Hamming benzerliği (0–16) | search_query + query_vectors | 2'den az farklı sorgu | 0.0014 |
| 112 | `s_requery_share` | search_raw | search: tekrar/çeşitlilik | birden fazla günde tekrar edilen sorguların payı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0014 |
| 113 | `visit_cnt_w3` | visit | visit: pencereler | son 3 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0014 |
| 114 | `visit_gap_min` | visit | visit: boşluklar | ziyaret günleri arası boşlukların (gün) en küçüğü | page_visit | 2'den az ziyaret günü | 0.0013 |
| 115 | `buy_n` | base | base: sayımlar | tüm dönemde (140 gün) satın alma satır sayısı (ham) | product_buy | yok (sayım; olay yoksa 0) | 0.0012 |
| 116 | `visit_urls_w56` | visit | visit: pencereler | son 56 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0012 |
| 117 | `s_days_w28` | search_raw | search: pencereler | son 28 günde arama yapılan gün sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0012 |
| 118 | `s_default_n` | search_raw | search: varsayılan sorgu | varsayılan/boş sorgu kodunun (tüm aramaların ~%30'u) kullanım sayısı | search_query + query_vectors | yok (sayım; olay yoksa 0) | 0.0012 |
| 119 | `s_q_personal_share` | search_raw | search: sorgu LOO istatistikleri | başka kimsenin aramadığı kodların payı | search_query + query_vectors | varsayılan olmayan arama yok | 0.0012 |
| 120 | `search_n_w7` | base | base: sayımlar | son 7 günde arama satır sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0011 |
| 121 | `p_fast_cat_share` | prod | prod: kategori tekrar döngüsü | alım günlerinin, döngüsü ≤ 21 gün olan (hızlı tekrar edilen) kategorilerdeki payı | product_buy / add_to_cart / remove_from_cart (tekil) + product_properties | hiç alım yok | 0.0010 |
| 122 | `remove_n` | base | base: sayımlar | tüm dönemde (140 gün) sepetten çıkarma satır sayısı (ham) | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0009 |
| 123 | `add_n_w7` | base | base: sayımlar | son 7 günde sepete ekleme satır sayısı (ham) | add_to_cart | yok (sayım; olay yoksa 0) | 0.0008 |
| 124 | `search_n` | base | base: sayımlar | tüm dönemde (140 gün) arama satır sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0008 |
| 125 | `search_days` | base | base: recency/frekans | arama yapılan farklı gün sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0008 |
| 126 | `s_ham_max_last5` | search_raw | search: Hamming tutarlılığı | aynı çiftler arasında en yüksek Hamming benzerliği | search_query + query_vectors | 2'den az farklı sorgu | 0.0008 |
| 127 | `s_n_w56` | search_raw | search: pencereler | son 56 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0008 |
| 128 | `visit_days_w7` | visit | visit: pencereler | son 7 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0007 |
| 129 | `add_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) sepete ekleme satır sayısı (aynı gün tekrarları silinmiş) | add_to_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0007 |
| 130 | `add_n_dd_w7` | base | base: sayımlar | son 7 günde sepete ekleme satır sayısı (aynı gün tekrarları silinmiş) | add_to_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0007 |
| 131 | `visit_cnt_w28` | visit | visit: pencereler | son 28 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0007 |
| 132 | `s_ham_last2` | search_raw | search: Hamming tutarlılığı | son iki farklı sorgu arasındaki Hamming benzerliği | search_query + query_vectors | 2'den az farklı sorgu | 0.0006 |
| 133 | `visit_days_w4` | visit | visit: pencereler | son 4 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0006 |
| 134 | `search_n_w28` | base | base: sayımlar | son 28 günde arama satır sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0006 |
| 135 | `s_n_w4` | search_raw | search: pencereler | son 4 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0006 |
| 136 | `visit_urls_w28` | visit | visit: pencereler | son 28 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0005 |
| 137 | `visit_days_w3` | visit | visit: pencereler | son 3 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0005 |
| 138 | `visit_cnt_w7` | visit | visit: pencereler | son 7 günde toplam sayfa görüntüleme | page_visit | yok (sayım; olay yoksa 0) | 0.0005 |
| 139 | `visit_urls_w14` | visit | visit: pencereler | son 14 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0005 |
| 140 | `remove_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) sepetten çıkarma satır sayısı (aynı gün tekrarları silinmiş) | remove_from_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0005 |
| 141 | `add_n_w28` | base | base: sayımlar | son 28 günde sepete ekleme satır sayısı (ham) | add_to_cart | yok (sayım; olay yoksa 0) | 0.0005 |
| 142 | `search_n_dd` | base | base: sayımlar | tüm dönemde (140 gün) arama satır sayısı (aynı gün tekrarları silinmiş) | search_query (tekil) | yok (sayım; olay yoksa 0) | 0.0005 |
| 143 | `remove_n_w28` | base | base: sayımlar | son 28 günde sepetten çıkarma satır sayısı (ham) | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0004 |
| 144 | `s_days_w7` | search_raw | search: pencereler | son 7 günde arama yapılan gün sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0004 |
| 145 | `s_n_w14` | search_raw | search: pencereler | son 14 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0004 |
| 146 | `s_n_w2` | search_raw | search: pencereler | son 2 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0004 |
| 147 | `buy_n_w28` | base | base: sayımlar | son 28 günde satın alma satır sayısı (ham) | product_buy | yok (sayım; olay yoksa 0) | 0.0004 |
| 148 | `s_nd_distinct_w140` | search_raw | search: pencereler | son 140 günde farklı (varsayılan olmayan) sorgu kodu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0003 |
| 149 | `remove_days` | base | base: recency/frekans | sepetten çıkarma yapılan farklı gün sayısı | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0003 |
| 150 | `s_q_buyday_max_w7` | search_raw | search: sorgu LOO istatistikleri | son 7 gündeki sorgular arasında en yüksek aynı gün alım oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | son 7 günde arama yok | 0.0003 |
| 151 | `search_n_dd_w28` | base | base: sayımlar | son 28 günde arama satır sayısı (aynı gün tekrarları silinmiş) | search_query (tekil) | yok (sayım; olay yoksa 0) | 0.0003 |
| 152 | `s_n_w1` | search_raw | search: pencereler | son 1 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0003 |
| 153 | `s_q_addday_max_w7` | search_raw | search: sorgu LOO istatistikleri | son 7 gündeki sorgular arasında en yüksek aynı gün sepete ekleme oranı | search_query + query_vectors + product_buy/add_to_cart (tekil) | son 7 günde arama yok | 0.0003 |
| 154 | `visit_urls_w1` | visit | visit: pencereler | son 1 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0003 |
| 155 | `buy_n_dd_w28` | base | base: sayımlar | son 28 günde satın alma satır sayısı (aynı gün tekrarları silinmiş) | product_buy (tekil) | yok (sayım; olay yoksa 0) | 0.0003 |
| 156 | `visit_urls_w7` | visit | visit: pencereler | son 7 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0003 |
| 157 | `s_n_w7` | search_raw | search: pencereler | son 7 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0002 |
| 158 | `visit_urls_w4` | visit | visit: pencereler | son 4 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0002 |
| 159 | `remove_n_dd_w28` | base | base: sayımlar | son 28 günde sepetten çıkarma satır sayısı (aynı gün tekrarları silinmiş) | remove_from_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0002 |
| 160 | `s_nd_n_w28` | search_raw | search: pencereler | son 28 günde varsayılan olmayan sorgu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0002 |
| 161 | `visit_urls_w3` | visit | visit: pencereler | son 3 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0002 |
| 162 | `s_n_w28` | search_raw | search: pencereler | son 28 günde arama satırı sayısı (ham) | search_query | yok (sayım; olay yoksa 0) | 0.0002 |
| 163 | `s_nd_distinct_w28` | search_raw | search: pencereler | son 28 günde farklı (varsayılan olmayan) sorgu kodu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0001 |
| 164 | `visit_urls_w2` | visit | visit: pencereler | son 2 günde farklı URL sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0001 |
| 165 | `buy_n_w7` | base | base: sayımlar | son 7 günde satın alma satır sayısı (ham) | product_buy | yok (sayım; olay yoksa 0) | 0.0001 |
| 166 | `remove_n_w7` | base | base: sayımlar | son 7 günde sepetten çıkarma satır sayısı (ham) | remove_from_cart | yok (sayım; olay yoksa 0) | 0.0001 |
| 167 | `s_nd_n_w7` | search_raw | search: pencereler | son 7 günde varsayılan olmayan sorgu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0001 |
| 168 | `buy_n_dd_w7` | base | base: sayımlar | son 7 günde satın alma satır sayısı (aynı gün tekrarları silinmiş) | product_buy (tekil) | yok (sayım; olay yoksa 0) | 0.0001 |
| 169 | `search_n_dd_w7` | base | base: sayımlar | son 7 günde arama satır sayısı (aynı gün tekrarları silinmiş) | search_query (tekil) | yok (sayım; olay yoksa 0) | 0.0001 |
| 170 | `remove_n_dd_w7` | base | base: sayımlar | son 7 günde sepetten çıkarma satır sayısı (aynı gün tekrarları silinmiş) | remove_from_cart (tekil) | yok (sayım; olay yoksa 0) | 0.0000 |
| 171 | `visit_days_w2` | visit | visit: pencereler | son 2 günde ziyaret yapılan gün sayısı | page_visit | yok (sayım; olay yoksa 0) | 0.0000 |
| 172 | `s_nd_distinct_w7` | search_raw | search: pencereler | son 7 günde farklı (varsayılan olmayan) sorgu kodu sayısı | search_query | yok (sayım; olay yoksa 0) | 0.0000 |
| 173 | `has_purchase_history` | base | base: segment | geçmişte en az bir satın alma var mı (0/1) | product_buy | yok | 0.0000 |

## Reddedilen aileler

- **cart (49 sütun; açık sepet, sepet→alım dönüşümü, LOO ürün dönüşüm oranı, pencereler, fiyat).** Base4 üzerine Δ +0.00009 (ham) / +0.00004 (tekil). base + visit + prod üzerine 3 seed: ortalama Δ +0.00003, t = 0.23, 8/15 pozitif. Sepet bilgisinin büyük kısmı base'teki add_*/remove_* sayım ve recency'lerinde zaten var. Açık sepet özellikleri tek başına da zayıf (en iyisi tek değişkenli AUC ≈ 0.58).
- **buy (101 sütun; pencereler, alım günleri arası boşluklar/gecikme oranı, fiyat, tekrar alınan ürünler).** 3 seed: ortalama Δ +0.00008, t = 0.56, 7/15. Satın alma bilgisini base'teki buy_days, buy_rec, buy_n_dd ve prod'un kategori döngüsü özellikleri taşıyor. Tekil varyant hamdan iyiydi (aynı gün alım tekrarlarının kayıt hatası olmasıyla tutarlı).
- **act (122 sütun; tüm olay türleri üzerinden pencereler, momentum, aktif gün serileri, karışım payları, sönümlenen sayımlar).** Visit üzerine sınırdaydı (+0.00026). Prod da eklenince 3 seed: ortalama Δ +0.00015, t = 1.20, 10/15. Genel aktivite bilgisi base (any_rec, act_days) ve visit pencerelerinde zaten var.
- **btyd (3 sütun; BG/NBD: P(alive), 7/14 günlük beklenen alım).** 3 seed: ortalama Δ −0.00006, t = −0.48, 6/15. Not: MLE, a parametresini alt sınıra (1.0001) itti; beklenen alım formülü bu bölgede kararsız. Red, sinyal yokluğundan çok uyumun iç optimumda yakınsamamasından kaynaklanıyor olabilir.
- **dup (13 sütun; kullanıcı başına aynı gün tekrar payı/sayısı).** Base4 üzerine Δ −0.00013. Tekrar sayıları büyük ölçüde hacmin bir vekili.
- **promo (21 sütun; etiketsiz spike günlerine maruziyet, son iki spike dönemi, ilk görülme günü, tek aktif günün bağlamı).** Tam aile ve 4 alt grubun hepsi seed-42 taramasında negatif (−0.00014 … −0.00032). Son spike dönemi (11-04…06) recency ile örtüşüyor. Tek gün aktif kullanıcılar için hedeflenen bağlam özellikleri Q1'de bile −0.0007.
- **cluster (35 sütun; ürün adı kodlarından kategori kümeleri, birlikte ziyaret URL kümeleri, sorgu kümeleri ve bunların LOO istatistikleri; k100/k300).** Tüm varyantlar ve alt gruplar seed-42 taramasında negatif (−0.00004 … −0.00049). Küme düzeyi istatistikler nadir URL'lerde çok daha kararlı (split-half 0.93 vs 0.09), ama modelde zaten bulunan URL düzeyi maksimumların üzerine bilgi eklemiyor.
- **hist / histm (Track B; tarihsel 14 günlük alım oranı, URL/sorgu ileriye dönük alım oranları, snapshot LightGBM skoru).** Δ −0.00018 / −0.00008 (seed 42). hist_model_score tek başına 0.7765 AUC veriyor, ama Track A skoruyla Spearman korelasyonu 0.944: aynı genel eğilimi tekrar öğreniyor.

