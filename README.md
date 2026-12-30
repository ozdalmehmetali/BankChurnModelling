# Banka Müşteri Kaybı (Churn) Tahmini ve Kâr Odaklı Tutundurma Stratejisi

10.000 bireysel banka müşterisi (`Churn_Modelling.csv`) üzerinde kurgulanmış, veri sızıntısından arındırılmış uçtan uca müşteri kaybı modellemesi ve kâr odaklı tutundurma (retention) çalışması.

Bu proje yalnızca sınıflandırma metriklerinde durmak yerine **olasılık kalibrasyonunu (`LogLoss` / `Brier Score`)** optimize eder ve klasik sabit eşik yaklaşımlarını **müşteri bazlı Dinamik Beklenen Kâr kuralıyla** karşılaştırır. Sonuç olarak, F1 odaklı hedeflemeye göre **+$64.302 (+%24,5)**, en iyi sabit kâr eşiğine göre ise **54 daha az müşteriye bütçe harcayarak +$20.776 (+%6,8) daha fazla test net kârı** üretir.

---

## Temel Sonuçlar (Dokunulmamış Test Seti — 2.000 Müşteri)

| Metrik / Strateji | Sonuç | Notlar |
|---|---|---|
| **Test ROC-AUC** | `0.8739` | Tuned CatBoost + Top-3 FE (OOF: `0.8702`) |
| **Test PR-AUC** | `0.7284` | Pozitif sınıf (churn) oranı: `%20,35` |
| **Test LogLoss** | `0.3230` | OOF: `0.3289` |
| **Test Brier Score** | `0.0974` | Naive referans: `0.1621` (**Brier Skill Score: `0.3991`**) |
| **Net Kâr (Dinamik Beklenen Kâr Kuralı)** | **`$326.815,15`** | **960 müşteri hedeflendi** (`%30` ikna oranı senaryosu) |

---

## Metodoloji ve Veri Sızıntısının Önlenmesi

Tüm modelleme kararları, train-test ve çapraz doğrulama (CV) sızıntısını tamamen kapatacak şekilde tasarlandı:

1. **Önce Ayrım (Split First):** Herhangi bir EDA, aykırı değer baskılama veya encoding işleminden önce tabakalı %80/%20 ayrım (`8.000` train / `2.000` test) yapıldı.
2. **Yalnızca Train'den Öğrenilen Ön İşleme:** IQR aykırı değer eşikleri (`%5–%95`) ve One-Hot Encoding sütun şemaları yalnızca `train_df` üzerinden hesaplanıp `test_df`'e uygulandı.
3. **Out-of-Fold (OOF) Eşik Seçimi:** Tüm eşik taramaları ve iş kuralı kıyaslamaları 5-Fold Stratified CV OOF tahminleri üzerinden yapıldı; `X_test` yalnızca final raporunda tek kez değerlendirildi.
4. **Kalibre Olasılıklar:** Beklenen kâr hesabının gerçek churn olasılıklarıyla çalışması için olasılıkları yukarı iten `class_weight="balanced"` bilinçli olarak kullanılmadı.

---

## Keşifçi Veri Analizi Bulguları (Train Seti)

* **Doğrusal olmayan ürün sayısı ilişkisi:** **2 ürüne** sahip müşteriler en düşük kayıp oranına (`%7,38`) sahipken, 1 ürünlü müşterilerde kayıp oranı `%27,98`, 3 üründe `%82,13`, 4 üründe `%100,00` seviyesine çıkıyor.
* **Hesap bakiyesi etkisi:** Pozitif bakiyeli müşterilerde kayıp oranı `%24,21` iken, sıfır bakiyeli hesaplarda `%13,59`.

---

## Model Karşılaştırması (5-Fold Stratified CV)

Tüm baseline modeller aynı 5-fold CV bölünmesi üzerinde kıyaslandı (`StandardScaler` yalnızca `LogisticRegression` için `Pipeline` içinde uygulandı):

| Model | CV ROC-AUC | CV LogLoss |
|---|---:|---:|
| Logistic Regression | `0.7628` | `0.4309` |
| XGBoost (varsayılan) | `0.8411` | `0.3833` |
| Random Forest | `0.8503` | `0.3636` |
| LightGBM | `0.8606` | `0.3423` |
| **CatBoost** | **`0.8631`** | **`0.3367`** |

Hem ayrıştırma gücü (`ROC-AUC`) hem de olasılık kalitesinde (`LogLoss`) birinci olduğu için final model ailesi olarak **CatBoost** seçildi.

---

## Kanıta Dayalı Özellik Mühendisliği (Feature Engineering)

Üretilen değişkenleri körlemesine tutmak yerine, bankacılık alanından 8 aday değişken CatBoost 5-fold CV üzerinde tek tek test edildi. Gürültü yaratan veya nötr kalan 5 değişken elendi; hem `ROC-AUC` hem `LogLoss` metriğini iyileştiren yalnızca **3 değişken** korundu:

* `NEW_IS_ZERO_BALANCE`: Hesap bakiyesinin sıfır olup olmadığını gösteren ikili bayrak (`Balance == 0`)
* `NEW_BALANCE_PER_PRODUCT`: Aktif ürün başına düşen bakiye (`Balance / NumOfProducts`)
* `NEW_HIGH_PRODUCT_RISK`: Yüksek kayıp riskli 3 ve üzeri ürün bayrağı (`NumOfProducts >= 3`)

| Değişken Seti (Varsayılan CatBoost) | CV ROC-AUC | CV LogLoss |
|---|---|---|
| Baseline (Ham Değişkenler) | `0.8631 ± 0.0116` | `0.3367 ± 0.0145` |
| + Top-2 Bakiye Değişkenleri | `0.8639 ± 0.0105` | `0.3365 ± 0.0132` |
| **+ Top-3 Değişken (Seçilen)** | **`0.8645 ± 0.0112`** | **`0.3354 ± 0.0136`** |

> *Not:* Veri seti 10 sütunluk statik bir anlık görüntü olduğundan FE katkısı (`+0.0014` AUC) mütevazıdır ve fold standart sapması içindedir. Gereksiz değişkenlerin budanması modeli yalın tutarken CV varyansını düşürmüştür. `neg_log_loss` hedefiyle yapılan hiperparametre optimizasyonu (`RandomizedSearchCV`) OOF ROC-AUC skorunu **`0.8702`**, Test ROC-AUC skorunu **`0.8739`** seviyesine taşımıştır.

![Değişken Önem Düzeyleri](feature_importance.png)

---

## Olasılık Kalibrasyonu

Beklenen değer bazlı karar kuralları yalnızca sıralama başarısına değil, tahmin edilen olasılıkların gerçekliğe yakınlığına dayanır. CatBoost, **`0.0974` Test Brier Score** (`OOF: 0.0999`) elde ederek naive sınıf ortalaması tahminine (`0.1621`) kıyasla olasılık karesel hatasını **%39,9** azalttı ve ek kalibrasyona gerek bırakmadı.

![Kalibrasyon Eğrisi](calibration_curve.png)

---

## İş Etkisi: Sabit Eşikler vs. Dinamik Beklenen Kâr Kuralı

### Kampanya Ekonomisi Varsayımları
* **Tutundurma kampanya maliyeti (`C`):** Hedeflenen müşteri başına `$100`
* **Yıllık müşteri değeri (`V_i`):** `max(Balance_i * 0.04, $300)`
* **İkna / elde tutma oranı (`r`):** `%30` (baz senaryo); `%15` ve `%45` ile stres testine tabi tutuldu

### Müşteri Bazlı Karar Kuralı
Müşteri `i`, yalnızca beklenen kurtarma getirisi kampanya maliyetini aşıyorsa hedeflenir:

```text
p_i * V_i * r > C
```

### Test Seti Strateji Karşılaştırması (2.000 Müşteri, Baz Senaryo `r = %30`)

| Strateji | Eşik Kaynağı | Hedeflenen Müşteri | Test Net Kârı | Dinamik Kurala Göre Fark |
|---|---|---:|---:|---:|
| Herkesi Hedefle | Yok | 2.000 | `$250.129,97` | `-$76.685,18` |
| Sabit F1 Eşiği (`0.30`) | OOF Maks. F1 | 438 | `$262.512,67` | `-$64.302,48` |
| Sabit Kâr Eşiği (`0.10`) | OOF Maks. Kâr | 1.014 | `$306.039,44` | `-$20.775,71` |
| **Dinamik Beklenen Kâr Kuralı** | **Müşteri Bazlı EV > 0** | **960** | **`$326.815,15`** | **En İyi (Sabit Kâra göre `+%6,8`)** |

**ML doğruluğu düşerken kâr neden artıyor?** Dinamik kural altında test accuracy `0.60`, F1 ise `0.42` (`Recall: 0.70`, `Precision: 0.30`) çıkıyor. Bu durum kasıtlıdır: sıfır bakiyeli bir müşterinin maksimum beklenen tutundurma getirisi `$90` (`$300 * 0.30`) olup `$100` kampanya maliyetinin altındadır — bu müşterileri churn etseler bile pas geçmek kârı korur. Buna karşılık yüksek bakiyeli müşteriler düşük churn olasılıklarında bile hedeflenmeye değerdir.

---

## Duyarlılık Analizi (İkna Oranı Stres Testi)

Her senaryoda sabit kâr eşiği yalnızca OOF tahminleri üzerinde yeniden optimize edildi:

| İkna Oranı (`r`) | Herkesi Hedefle | Sabit F1 (`0.30`) | Sabit Kâr (OOF Eşiği) | Dinamik Kural (Hedef) | Sabit Kâra Göre Artış |
|---|---:|---:|---:|---:|---:|
| **%15 (Kötümser)** | `$25.064,98` | `$109.356,33` | `$110.763,16` (`0.15`) | **`$127.584,75`** (`618`) | **`+%15,2`** |
| **%30 (Baz)** | `$250.129,97` | `$262.512,67` | `$306.039,44` (`0.10`) | **`$326.815,15`** (`960`) | **`+%6,8`** |
| **%45 (İyimser)** | `$475.194,95` | `$415.669,00` | `$516.234,51` (`0.05`) | **`$534.555,88`** (`1.158`) | **`+%3,5`** |

Özellikle `%45` senaryosunda **F1 optimizasyonu (`$415.669`), herkesi körlemesine hedeflemekten (`$475.195`) `$59.526` daha kötü** performans veriyor; bu da iş ekonomisine hizalanmış karar kurallarının genel sınıflandırma eşiklerine üstünlüğünü doğrudan gösteriyor.

---

## Kısıtlar ve Sonraki Adımlar

* **Sabit ikna oranı varsayımı:** Simülasyon, hedeflenen her churn müşterisinin aynı `r` oranıyla ikna olduğunu varsayar. Canlı ortamda teklifsiz de kalacak müşterilerle gerçekten ikna edilebilir kesimi ayırmak için **A/B testi** ve **Uplift Modeling (CATE)** gerekir.
* **Statik veri seti:** Veri setinde zaman serisi işlem geçmişi (ör. son 3–6 aydaki bakiye erimesi) bulunmadığı için model ayrıştırma gücü `~0.87` ROC-AUC tavanında kalır.
* **Temsili finansallar:** Operasyonel kullanım öncesinde maliyet ve marj varsayımları bankanın gerçek LTV/CAC verileriyle kalibre edilmelidir.

---

## Çalıştırma

```bash
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm xgboost catboost
python churn_modelling.py
```
