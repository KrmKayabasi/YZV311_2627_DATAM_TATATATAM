## Kılavuz

Bu projenin amacı, geçmiş kullanıcı davranışlarından yararlanarak her test kullanıcısının **10–23 Kasım 2022** tarihleri arasındaki 14 günlük hedef dönemde en az bir satın alma yapıp yapmayacağını tahmin etmektir.

Problem **ikili sınıflandırmadır (binary classification)**. Gerçek hedef `purchase_next_14d`, satın alma yapan kullanıcı için **1**, yapmayan kullanıcı için **0** değerini alır. Modelin teslim edilecek tahmini ise **0 ile 1 arasında sürekli bir skor** olmalıdır. Daha yüksek skor, daha yüksek satın alma eğilimini ifade eder. Etiketler olasılığa dönüştürülmez; model, 0/1 etiketlerden öğrenerek skor üretir. Sürekli skor üretilmesi problemi regresyona dönüştürmez.

Sınıf olasılığı sunan bir modelde pozitif sınıfa ait olasılık kullanılabilir (örneğin `predict_proba` çıktısındaki sınıf **1** skoru). Teslim için bu skorlara eşik uygulayıp onları kesin 0/1 sınıf tahminlerine dönüştürmeyin.

### Kullanıcı dosyaları
`users/` klasöründe bulunur.

| Dosya | Açıklama |
|---|---|
| `train_users.csv` | **Eğitim** amaçlı 262.075 kullanıcı. Yalnızca **user_id** içerir |
| `train_labels.csv` | **user_id** ve **purchase_next_14d** içerir. Her eğitim kullanıcısının tam bir etiketi vardır: **10–23 Kasım 2022** döneminde en az bir satın alma yaptıysa **1**, aksi halde **0**. Veri sızıntısını önlemek için hedef dönemin ayrıntılı satın alma olayları paylaşılmamıştır |
| `test_users.csv` | Tahminlerin gönderileceği 200.000 kullanıcı. `train_users.csv` ile ortak kullanıcı yoktur. Yalnızca **user_id** içerir |
| `sample_submission.csv` | **user_id** ve **purchase_next_14d** sütunlarını içeren örnek teslim dosyasıdır. Kullanıcılar ve satır sırası korunarak örnek skorlar model tahminleriyle değiştirilir |

Kullanıcı dosyaları hangi kullanıcıların eğitim veya tahmin için kullanılacağını belirler; davranış özelliklerini içermez. `user_id`, özellikleri ve etiketleri doğru kullanıcıyla eşleştirmek için kullanılan anahtardır. Modelin girdileri, geçmiş olaylardan ve ürün meta verilerinden oluşturulur.

---

### Olay dosyaları
Yalnızca geçmiş davranışları içerir. Geçmiş dönem **2022-06-23 ile 2022-11-09** arasındadır. Hedef dönem **2022-11-10 ile 2022-11-23** arasındadır. `events/` klasöründe bulunur.

| Dosya | Açıklama |
|---|---|
| `product_buy.parquet`| Geçmişteki satın alma olaylarını içerir. Sütunlar **user_id**, **sku_id** ve **event_date**'dir |
| `add_to_cart.parquet`| Geçmişteki sepete ekleme olaylarını içerir. Sütunlar **user_id**, **sku_id** ve **event_date**'dir |
| `remove_from_cart.parquet`| Geçmişteki sepetten çıkarma olaylarını içerir. Sütunlar **user_id**, **sku_id** ve **event_date**'dir |
| `search_query.parquet`| Geçmişteki arama olaylarını içerir. Sütunlar **user_id**, **query** ve **event_date**'dir. **query**, *string* olarak depolanan *16 boyutlu* bir vektördür |
| `page_visit.parquet`| **user_id**, **event_date** ve **url_id** *(user_id-event_date-url_id kombinasyonu)* ile toplulaştırılmış ve **page_visit_count** değerini gösteren geçmiş sayfa ziyaret davranışlarını içerir |
| `product_properties.parquet`| Ürün meta verilerini içerir. Sütunlar **sku_id**, **category_id**, **price** ve **name**'dir. **price**, bir fiyat grubunu (*price bucket*) temsil eder; doğrudan ürün fiyatı değildir. Grup sınırları kaynak açıklamada belirtilmemiştir. **name**, *string* olarak depolanan *16 boyutlu* bir vektördür |

`events/` yalnızca eğitim kullanıcılarına ait bir klasör değildir. Test kullanıcılarının geçmiş olaylarının burada bulunması beklenen ve özellik üretiminde kullanılabilecek bir durumdur; tek başına veri sızıntısı değildir. Bu kayıtları test kullanıcısına ait oldukları için silmeyin. Bir kullanıcının belirli bir olay dosyasında kaydı bulunmayabilir.

**sku_id (stok kimliği)**; bir ürünün renk, hafıza ve boyut gibi çeşitli özelliklerine göre ayrılmış en alt seviyedeki halidir. Product ID ise genel bir ürün modelini temsil eder, modelin alt özelliklerine göre değişmez. Örnek olarak:
- Phone X - Siyah - 128 GB  --->   (SKU_101) (PID_101)
- Phone X - Siyah - 256 GB ---> (SKU_102) (PID_101)
- Phone X - Mavi - 128 GB ---> (SKU_103) (PID_101)

---

## Data Leakage
Model özelliklerini yalnızca **2022-06-23 ile 2022-11-09** tarihlerini kapsayan geçmiş olaylardan ve sağlanan ürün meta verilerinden oluşturun.

`train_labels.csv` dosyasını yalnızca **denetimli öğrenme hedefi (supervised target)** olarak kullanın. Özellikleri oluştururken etiketin kendisini doğrudan veya dolaylı olarak kullanmayın.

**2022-11-10 ile 2022-11-23** arasındaki hedef döneme ait hiçbir bilgiden özellik türetmeyin. Eğitim ve test kullanıcılarının ayrık olması gerekli bir kontroldür; tek başına tüm veri sızıntısı olasılıklarını dışlamaz.

Ölçekleme, öğrenilen eksik değer doldurma ve özellik seçimi gibi veriden öğrenilen dönüşümleri validation/test verisine fit etmeyin. Yerel doğrulamada dönüşümleri eğitim bölümünde öğrenip validation bölümüne uygulayın.

---

## Özellik üretimi ve modelleme akışı

Modelleme tablosunda her satır bir kullanıcıyı temsil eder. Örnek özellikler: son 7 gündeki sepete ekleme kayıt sayısı, geçmiş satın alma kayıt sayısı, benzersiz ürün sayısı ve tahmin başlangıcı olan **10 Kasım 2022** itibarıyla son ziyaretten beri geçen süre. `page_visit` zaten toplulaştırıldığı için toplam ziyaret sayısını hesaplarken `page_visit_count` değerlerini kullanın.

1. **Eğitim ve validation kullanıcılarını belirleyin.** `train_users.csv` ile `train_labels.csv` dosyalarını `user_id` üzerinden eşleştirin. Bu kullanıcıları hedef etikete göre **stratified %80 eğitim / %20 validation** olarak ayırın. Tekrarlanabilirlik için sabit bir rastgelelik tohumu kullanın ve kullanıcı listelerini saklayın. Ayrımı olay satırları üzerinde yapmayın: aynı kullanıcı iki bölümde birden bulunmamalıdır.
2. **Her grubun kendi geçmiş olaylarından aynı özellikleri üretin.** Kullanıcı içeren olay tablolarını eğitim, validation ve `test_users.csv` kullanıcı listelerine göre filtreleyin. Yalnızca test kullanıcılarını çıkarmak yerine eğitim kullanıcılarının üyeliğini açıkça kontrol edin. `product_properties.parquet` kullanıcı olayı değil, ortak ürün meta verisidir; gerektiğinde `sku_id` üzerinden eşleştirin. Tüm gruplarda aynı özellik tanımlarını, geçmiş dönem sınırlarını ve sütunlarını kullanın.
3. **Kullanıcı bazındaki model girdilerini oluşturun.** Her grubun kullanıcı listesini temel alıp özellikleri `user_id` üzerinden **left join** ile ekleyin. Hiç olay kaydı olmayan kullanıcıları da koruyun. Kayıt sayısı gibi özelliklerde bulunmayan kayıtları **0** ile temsil edebilirsiniz; diğer eksik değerleri özelliğin anlamına göre ele alın. Eğitim ve validation hedeflerini `train_labels.csv` üzerinden eşleştirin; satır sırasına güvenmeyin.
4. **Modeli eğitim grubunda eğitin, validation grubunda değerlendirin.** Ölçekleme, öğrenilen eksik değer doldurma ve özellik seçimi gibi dönüşümleri yalnızca eğitim grubunda fit edin; validation ve test gruplarına uygulayın. Modeli eğitim özellikleri ve etiketleriyle eğitin. Validation kullanıcıları için sürekli skor üretip bilinen etiketleriyle **ROC AUC** hesaplayın; model ve ayar seçimini bu değerlendirmeyle yapın. `test_users.csv` yerel validation kümesi değildir: gerçek etiketleri paylaşılmadığından yerel performans ölçümü için kullanılamaz.
5. **Seçilen modeli tüm eğitim kullanıcılarıyla yeniden eğitip teslimi hazırlayın.** Ayarlar belirlendikten sonra dönüşümleri ve modeli, önceki validation kullanıcıları da dahil olmak üzere tüm `train_users.csv` kullanıcılarının özellikleri ve etiketleriyle yeniden fit edin. `test_users.csv` kullanıcılarının kendi geçmişinden üretilmiş özelliklerine bu dönüşümleri uygulayıp skorlarını hesaplayın. Test kullanıcılarını modelin fit işlemine katmayın. Skorları `sample_submission.csv` dosyasına `user_id` üzerinden eşleştirerek kullanıcıları ve satır sırasını koruyun.

Olayları bu gruplara göre ayrı dosyalara kaydetmek isteğe bağlıdır; aynı ayrım bellekte filtrelerle de yapılabilir. Test kullanıcılarının geçmiş kayıtları, tahmin girdilerini üretmek için saklanmalıdır. Kaggle'a gönderilenler bu kullanıcıların tahmin skorlarıdır; Kaggle bunları gizli tuttuğu gerçek hedef etiketleriyle değerlendirir.

## Değerlendirme

Birincil yarışma metriği **ROC AUC**'dir. Metrik, satın alan kullanıcıların satın almayanlardan ne kadar iyi ayrıldığını skor sıralaması üzerinden değerlendirir. **0,5** rastgele sıralama düzeyine, **1,0** kusursuz ayrıma karşılık gelir. Kaggle skorları sabit bir eşikle 0/1 sınıflarına dönüştürmez.

Yerel doğrulama ve raporda isteğe bağlı olarak Average Precision, ilk K kullanıcıda precision/recall, en yüksek skorlu %5 veya %10 kullanıcıda lift ve geçmiş satın alması olan/olmayan kullanıcılar için ayrı performans analizleri de kullanılabilir. Bunların tamamının raporlanması zorunlu değildir.

## Teslim dosyası

Teslim dosyası tam olarak şu iki sütunu içermelidir:

```csv
user_id,purchase_next_14d
user_000,0.73
user_001,0.08
```

Yukarıdaki kullanıcılar ve skorlar yalnızca format örneğidir.

- `sample_submission.csv` içindeki kullanıcıları ve satır sırasını koruyun.
- Her test kullanıcısı tam bir kez yer almalı; eksik, fazladan veya yinelenen kullanıcı bulunmamalıdır.
- Sütun adları tam olarak `user_id` ve `purchase_next_14d` olmalıdır.
- Her tahmin sayısal, sonlu ve **[0, 1]** aralığında olmalı; eksik değer bulunmamalıdır.
- Sürekli skorları gönderin; bunları eşikleyerek kesin 0/1 sınıf tahminlerine dönüştürmeyin.
- CSV kaydederken ek bir indeks sütunu yazmayın (pandas için `index=False`).

---

## Sınıf dengesi ve skorların yorumu

Eğitim kümesinde negatif kullanıcılar alt örneklenmiştir. **Pozitif kullanıcıların toplam eğitim kullanıcıları içindeki payı %20**'dir:

```text
pozitif eğitim kullanıcıları: 52.415
negatif eğitim kullanıcıları: 209.660
eğitim pozitif oranı: %20
```
Pozitif/negatif kullanıcı oranı ise **52.415 / 209.660 = 0,25**'tir; bu değer pozitif sınıfın toplam içindeki payından farklıdır.

Test kümesi doğal sınıf dağılımını korur ve pozitif sınıf oranı eğitimdeki %20'den düşüktür. Bu nedenle model çıktıları doğal test yaygınlığına göre kalibre olmayabilir. Örneğin **0,80** skorunu doğrudan gerçek dünyada **%80 satın alma olasılığı** olarak yorumlamak güvenilir olmayabilir. Bu yarışmada skorların öncelikli anlamı kullanıcıların satın alma eğilimine göre sıralanmasıdır; ROC AUC mutlak olasılıkların doğruluğunu ölçmez.
