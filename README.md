# Banka Müşteri Kaybı (Churn) Tahmini

## Çalışmanın Amacı

Bu çalışmanın amacı, bankadan ayrılma ihtimali yüksek müşterileri önceden tahmin eden bir makine öğrenmesi modeli geliştirmektir. Böylece riskli müşteriler erken fark edilip elde tutmaya yönelik aksiyonlar alınabilir.

Veri seti olarak `Churn_Modelling.csv` kullanılmıştır. Hedef değişken `Exited` olup müşterinin bankadan ayrılıp ayrılmadığını gösterir (1: ayrıldı, 0: kaldı).

## Neler Yaptık?

1. **Veri hazırlığı:** Modele katkısı olmayan `RowNumber`, `CustomerId` ve `Surname` kolonları çıkarıldı.
2. **Keşifçi veri analizi:** Veri yapısı, eksik ve tekrar eden kayıtlar, kategorik ve sayısal değişkenlerin dağılımları incelendi. Bakiyenin sıfır olması ve ürün sayısı ile müşteri kaybı arasındaki ilişkiye bakıldı.
3. **Aykırı değer kontrolü:** Sayısal değişkenler %5 ve %95 çeyrekliklerine göre kontrol edildi, sınır dışı değerler için eşik değerlerle baskılama adımı uygulandı.
4. **Baseline model:** Temel encoding işlemlerinden sonra LightGBM ile referans model kuruldu. Sınıf dengesizliği için `class_weight="balanced"` kullanıldı.
5. **Özellik mühendisliği:** Bakiye/maaş oranı, sıfır bakiye bilgisi, yaş ve kredi skoru grupları, aktiflik ve ürün sayısına dayalı yeni değişkenler üretildi.
6. **Encoding ve ölçeklendirme:** Kategorik değişkenlere Label Encoding ve One-Hot Encoding, sayısal değişkenlere StandardScaler uygulandı.
7. **Model ve değişken önemi:** Yeni değişkenlerle model tekrar eğitildi ve en önemli 15 değişken görselleştirildi.
8. **Hiperparametre optimizasyonu:** `RandomizedSearchCV` ile 30 farklı kombinasyon 5 katlı çapraz doğrulamayla ROC-AUC üzerinden denendi.
9. **Eşik analizi:** 0.30 ile 0.80 arasındaki karar eşikleri precision, recall ve F1 skorlarına göre test seti üzerinde karşılaştırıldı. Ayrılacak müşterileri daha fazla yakalamak için eşik 0.40 seçildi.

## Sonuçlar

| Metrik | Değer |
|---|---|
| Çapraz doğrulama ROC-AUC | 0.8640 |
| Test ROC-AUC | 0.8700 |
| Precision (ayrılan müşteri, eşik 0.40) | 0.44 |
| Recall (ayrılan müşteri, eşik 0.40) | 0.84 |
| F1 (ayrılan müşteri, eşik 0.40) | 0.57 |
| Accuracy (eşik 0.40) | 0.75 |

Seçilen eşikte model, test setinde ayrılan müşterilerin %84'ünü yakalamaktadır. Buna karşılık "ayrılacak" dediği müşterilerin %44'ü gerçekten ayrılmıştır.
