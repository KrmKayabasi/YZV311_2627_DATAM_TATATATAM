## Guide
Predictions should be continuous values between 0 and 1

### User files
Located at `users/` folder.

| File | Explanation |
|---|---|
| `train_users.csv` | 262,075 users for **training**. Contains only **user_id** |
| `train_labels.csv`| Contains both **user_id** and **purchase_next_14d**. Labels intentionally were created purchases observed between 2022-11-10 and 2022-11-23 to prevent data leakage |
| `test_users.csv` | 200,000 users whom predictions will be submitted. No joint users with `train_users.csv`. Contains only **user_id** |

### Event files
Contains historical behaviour only. Historical period is from **2022-06-23 to 2022-11-09**. Target period is from **2022-11-10 to 2022-11-23**. Located at `events/` folder.

| File | Explanation |
|---|---|
| `product_buy.parquet`| Contains historical purchase events. Columns are **user_id**, **sku_id** and **event_date** |
| `add_to_cart.parquet`| Contains historical add-to-cart events. Columns are **user_id**, **sku_id** and **event_date** |
| `remove_from_cart.parquet`| Contains historical remove-from-cart events. Columns are **user_id**, **sku_id** and **event_date** |
| `search_query.parquet`| Contains historical search events. Columns are **user_id**, **query** and **event_date**. **query** is a *16-dimensional* vector stored as *string* |
| `page_visit.parquet`| Contains historical page-visit behavior aggregated by **user_id**, **event_date** and **url_id** *(user-date-URL combination)* showing **page_visit_count** |
| `product_properties.parquet`| Contains product metadata. Columns are **sku_id**, **category_id**, **price** and **name**. **price** is a 2-digit integer and **name** is a *16-dimensional* vector stored as *string* |

## Data Leakage Rules
Build model features only from the historical event files covering **2022-06-23 through 2022-11-09**.

Use `train_labels.csv` only as the **supervised target**. Do not use the label itself, directly or indirectly, when constructing features.

Do not derive features from any information belonging to the target period, **2022-11-10 through 2022-11-23**.

## Caution
Training set keeps the positive(1)/negative(0) labeled user rate as 0.2 by negative downsampling: 

```text
positive training users: 52,415
negative training users: 209,660
training positive rate: 20%
```
However, this rate is artificially created and the rate is lower than 0.2 in test and real-world data. Therefore model outputs may not be calibrated to the natural test prevalance. Prediction scores should be interpreted as ranking scores instead of evaluating according to their exact numerical values.