import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from matplotlib import pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 500)


# ==============================================================================
# 1. VERİ YÜKLEME VE EN BAŞTA TRAIN / TEST AYRIMI
# ==============================================================================
df = pd.read_csv("datasets/Churn_Modelling.csv")
drop_cols = ["RowNumber", "CustomerId", "Surname"]
df.drop(drop_cols, axis=1, inplace=True)

train_df, test_df = train_test_split(
    df, test_size=0.20, random_state=42, stratify=df["Exited"]
)
train_df = train_df.copy()
test_df = test_df.copy()


# ==============================================================================
# 2. KEŞİFÇİ VERİ ANALİZİ (SADECE TRAIN ÜZERİNDE)
# ==============================================================================
def check_df(dataframe, head=5):
    print("Shape:", dataframe.shape)
    print("#" * 100)
    dataframe.info()
    print("#" * 100)
    print("First 5 values:\n", dataframe.head(head))
    print("#" * 100)
    print("Last 5 values:\n", dataframe.tail(head))
    print("#" * 100)
    print("Eksik değer sayısı:\n", dataframe.isnull().sum())
    print("#" * 100)
    print("Birebir aynı satır sayısı:", dataframe.duplicated().sum())
    print("#" * 100)
    print("Statistical:\n", dataframe.describe([0.01, 0.05, 0.1, 0.25, 0.50, 0.75, 0.95, 0.99]).T)
    print("#" * 100)

check_df(train_df)


def grab_col_names(dataframe, cat_th=10, car_th=20):
    cat_cols = [col for col in dataframe.columns if dataframe[col].dtypes in ["object", "category", "bool"]]
    num_but_cat = [
        col for col in dataframe.columns
        if dataframe[col].nunique() < cat_th and dataframe[col].dtypes not in ["object", "category", "bool"]
    ]
    cat_but_car = [
        col for col in dataframe.columns
        if dataframe[col].nunique() > car_th and dataframe[col].dtypes in ["object", "category", "bool"]
    ]

    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    num_cols = [col for col in dataframe.columns if dataframe[col].dtypes in ["int", "float"]]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    print(f"Observations: {dataframe.shape[0]}")
    print(f"Variables: {dataframe.shape[1]}")
    print(f"cat_cols: {len(cat_cols)}")
    print(f"num_cols: {len(num_cols)}")
    print(f"cat_but_car: {len(cat_but_car)}")
    print(f"num_but_cat: {len(num_but_cat)}")

    return cat_cols, num_cols, cat_but_car

cat_cols, num_cols, cat_but_car = grab_col_names(train_df)


def cat_summary(dataframe, col_name, plot=False):
    counts = dataframe[col_name].value_counts()
    print(pd.DataFrame({col_name: counts, "Ratio": 100 * counts / len(dataframe)}))
    print("#" * 50)
    if plot:
        plt.figure(figsize=(8, 4))
        ax = sns.countplot(
            x=col_name,
            hue=col_name,
            data=dataframe,
            order=counts.index,
            palette="viridis",
            legend=False,
        )
        total = len(dataframe)
        for p in ax.patches:
            count = int(p.get_height())
            pct = 100 * count / total
            ax.annotate(
                f"{count}\n(%{pct:.1f})",
                (p.get_x() + p.get_width() / 2, count),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        plt.title(f"{col_name} Dağılımı", fontsize=12, fontweight="bold")
        plt.ylabel("Adet")
        plt.xlabel(col_name)
        plt.ylim(0, counts.max() * 1.15)
        plt.tight_layout()
        plt.show()

for col in cat_cols:
    cat_summary(train_df, col, plot=True)


def num_summary(dataframe, col_name):
    quant = [0.01, 0.05, 0.1, 0.25, 0.50, 0.75, 0.95, 0.99]
    print(dataframe[col_name].describe(quant).T)

for col in num_cols:
    num_summary(train_df, col)


# ==============================================================================
# 3. AYKIRI DEĞER BASKILAMA (EŞİKLER SADECE TRAIN'DEN HESAPLANIR)
# ==============================================================================
def outlier_thresholds(dataframe, col_name, q1=0.05, q3=0.95):
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)
    iqr = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * iqr
    low_limit = quartile1 - 1.5 * iqr
    return low_limit, up_limit


def check_outlier(dataframe, col_name, low_limit, up_limit):
    return bool(((dataframe[col_name] > up_limit) | (dataframe[col_name] < low_limit)).any())


def replace_with_thresholds(dataframe, variable, low_limit, up_limit):
    dataframe[variable] = dataframe[variable].clip(lower=low_limit, upper=up_limit)


train_limits = {}
for col in num_cols:
    low_limit, up_limit = outlier_thresholds(train_df, col)
    train_limits[col] = (low_limit, up_limit)
    if check_outlier(train_df, col, low_limit, up_limit):
        replace_with_thresholds(train_df, col, low_limit, up_limit)
        replace_with_thresholds(test_df, col, low_limit, up_limit)

print("\n--- AYKIRI DEĞER KONTROLÜ (SONRASI - TRAIN) ---")
remaining_outliers = [
    col for col in num_cols
    if check_outlier(train_df, col, *train_limits[col])
]
print("Kalan aykırı değerli sütun sayısı:", len(remaining_outliers))

# Hedef kırılımları (sadece train üzerinden)
print("\n--- HEDEF KIRILIMLARI (TRAIN) ---")
print(train_df.groupby(train_df["Balance"] == 0)["Exited"].agg(["count", "mean"]))
print(train_df.groupby("NumOfProducts")["Exited"].agg(["count", "mean"]))


# ==============================================================================
# 4. BASELINE MODEL KIYASLAMASI (5-FOLD STRATIFIED CV)
# ==============================================================================
def encode_train_test(tr, te):
    tr, te = tr.copy(), te.copy()
    cat_to_ohe = [c for c in tr.columns if tr[c].dtype in ["object", "category"]]
    tr = pd.get_dummies(tr, columns=cat_to_ohe, drop_first=True, dtype=int)
    te = pd.get_dummies(te, columns=cat_to_ohe, drop_first=True, dtype=int)
    te = te.reindex(columns=tr.columns, fill_value=0)
    return tr, te


tr_base, te_base = encode_train_test(train_df, test_df)
X_base, y_base = tr_base.drop("Exited", axis=1), tr_base["Exited"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = [
    ("LogisticRegression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ("RandomForest", RandomForestClassifier(random_state=42)),
    ("XGBoost", XGBClassifier(eval_metric="logloss", random_state=42)),
    ("LightGBM", LGBMClassifier(random_state=42, n_jobs=1, verbose=-1)),
    ("CatBoost", CatBoostClassifier(verbose=False, random_state=42, thread_count=1)),
]

print(f"\n{'Model':<20} | {'CV ROC-AUC':>10} | {'CV LogLoss':>10}")
print("-" * 46)
for name, model in models:
    auc = cross_val_score(model, X_base, y_base, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
    ll = -cross_val_score(model, X_base, y_base, cv=cv, scoring="neg_log_loss", n_jobs=-1).mean()
    print(f"{name:<20} | {auc:>10.4f} | {ll:>10.4f}")


# ==============================================================================
# 5. FEATURE ENGINEERING (CV İLE DOĞRULANMIŞ TOP-3 DEĞİŞKEN)
# ==============================================================================
def apply_top3_features(dataframe):
    d = dataframe.copy()
    d["NEW_IS_ZERO_BALANCE"] = (d["Balance"] == 0).astype(int)
    d["NEW_BALANCE_PER_PRODUCT"] = d["Balance"] / d["NumOfProducts"]
    d["NEW_HIGH_PRODUCT_RISK"] = (d["NumOfProducts"] >= 3).astype(int)
    return d


tr_final, te_final = encode_train_test(
    apply_top3_features(train_df), apply_top3_features(test_df)
)

X_train, y_train = tr_final.drop("Exited", axis=1), tr_final["Exited"]
X_test, y_test = te_final.drop("Exited", axis=1), te_final["Exited"]

cat_check = CatBoostClassifier(verbose=False, random_state=42, thread_count=1)
fe_aucs = cross_val_score(cat_check, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
fe_lls = -cross_val_score(cat_check, X_train, y_train, cv=cv, scoring="neg_log_loss", n_jobs=-1)
print(
    f"\nCatBoost + Top-3 FE | CV ROC-AUC: {fe_aucs.mean():.4f} ± {fe_aucs.std():.4f} "
    f"| CV LogLoss: {fe_lls.mean():.4f} ± {fe_lls.std():.4f}"
)


# ==============================================================================
# 6. CATBOOST HİPERPARAMETRE OPTİMİZASYONU (SADECE TRAIN CV)
# ==============================================================================
cat_model = CatBoostClassifier(verbose=False, random_state=42, thread_count=1)

param_dist = {
    "iterations": [300, 500, 800],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "depth": [4, 5, 6],
    "l2_leaf_reg": [3, 5, 10, 15],
    "min_data_in_leaf": [10, 20, 40],
}

search = RandomizedSearchCV(
    estimator=cat_model,
    param_distributions=param_dist,
    n_iter=20,
    scoring="neg_log_loss",
    cv=cv,
    n_jobs=-1,
    random_state=42,
)
search.fit(X_train, y_train)
best_cat = search.best_estimator_

oof_proba = cross_val_predict(
    best_cat, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
)[:, 1]

print("\n================ TUNED CATBOOST (OOF) ================")
print("En İyi Parametreler:", search.best_params_)
print(f"Tuned OOF ROC-AUC  : {roc_auc_score(y_train, oof_proba):.4f}")
print(f"Tuned OOF LogLoss  : {log_loss(y_train, oof_proba):.4f}")

# Değişken Önem Düzeyleri
feat_imp = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": best_cat.feature_importances_,
}).sort_values("Importance", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(
    x="Importance",
    y="Feature",
    hue="Feature",
    data=feat_imp,
    palette="viridis",
    legend=False,
)
plt.title("Tuned CatBoost - Değişken Önem Düzeyleri", fontsize=12, fontweight="bold")
plt.xlabel("Önem Skoru")
plt.ylabel("Değişken")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
plt.show()


# ==============================================================================
# 7. İŞ OPTİMİZASYONU (OOF — SIFIR TEST SIZINTISI) & FİNAL TEST
# ==============================================================================
CAMPAIGN_COST = 100.0   # Müşteri başı kampanya/arama maliyeti ($)
RETENTION_RATE = 0.30   # Gerçek churner'ı elde tutma oranı (baz senaryo)
MARGIN_RATE = 0.04      # Yıllık bakiye kâr marjı
FLOOR_VALUE = 300.0     # 0 bakiyeli müşterinin taban yıllık değeri ($)


def net_profit(y_true, y_pred, cust_val, rate=RETENTION_RATE):
    saved = (cust_val[(y_true == 1) & (y_pred == 1)] * rate).sum()
    cost = (y_pred == 1).sum() * CAMPAIGN_COST
    return saved - cost


oof_cust_val = np.maximum(train_df["Balance"].values * MARGIN_RATE, FLOOR_VALUE)
test_cust_val = np.maximum(test_df["Balance"].values * MARGIN_RATE, FLOOR_VALUE)

# A) Sabit Eşik Taraması (OOF)
rows = []
for th in np.arange(0.05, 0.71, 0.05):
    pred = (oof_proba >= th).astype(int)
    rows.append({
        "Threshold": round(float(th), 2),
        "OOF_Precision": round(precision_score(y_train, pred, zero_division=0), 4),
        "OOF_Recall": round(recall_score(y_train, pred, zero_division=0), 4),
        "OOF_F1": round(f1_score(y_train, pred, zero_division=0), 4),
        "Targeted": int(pred.sum()),
        "OOF_NetProfit_$": round(net_profit(y_train.values, pred, oof_cust_val), 2),
    })

th_df = pd.DataFrame(rows)
print("\n--- OOF SABİT EŞİK TABLOSU ---")
print(th_df.to_string(index=False))

best_th_f1 = float(th_df.loc[th_df["OOF_F1"].idxmax(), "Threshold"])
best_th_profit = float(th_df.loc[th_df["OOF_NetProfit_$"].idxmax(), "Threshold"])

# B) Müşteri Bazlı Dinamik Beklenen Kâr Kuralı (OOF)
oof_pred_dyn = ((oof_proba * oof_cust_val * RETENTION_RATE) > CAMPAIGN_COST).astype(int)
print(f"\nOOF Net Kâr (Sabit Eşik={best_th_profit:.2f}) : ${th_df['OOF_NetProfit_$'].max():,.2f}")
print(
    f"OOF Net Kâr (Dinamik Kural)    : "
    f"${net_profit(y_train.values, oof_pred_dyn, oof_cust_val):,.2f} (Hedef: {oof_pred_dyn.sum()})"
)

# C) Final Test Değerlendirmesi (Dokunulmamış X_test)
test_proba = best_cat.predict_proba(X_test)[:, 1]

pred_all = np.ones(len(y_test), dtype=int)
pred_f1 = (test_proba >= best_th_f1).astype(int)
pred_fixed = (test_proba >= best_th_profit).astype(int)
pred_dyn = ((test_proba * test_cust_val * RETENTION_RATE) > CAMPAIGN_COST).astype(int)

print("\n================ FİNAL TEST SONUÇLARI ================")
print(f"Test ROC-AUC : {roc_auc_score(y_test, test_proba):.4f}")
print(f"Test PR-AUC  : {average_precision_score(y_test, test_proba):.4f}")
print(f"Test LogLoss : {log_loss(y_test, test_proba):.4f}")
print("-" * 54)
print(f"Herkesi Hedefle            : ${net_profit(y_test.values, pred_all, test_cust_val):,.2f} (Hedef: {pred_all.sum()})")
print(f"Sabit F1 Eşiği ({best_th_f1:.2f})      : ${net_profit(y_test.values, pred_f1, test_cust_val):,.2f} (Hedef: {pred_f1.sum()})")
print(f"Sabit Kâr Eşiği ({best_th_profit:.2f})     : ${net_profit(y_test.values, pred_fixed, test_cust_val):,.2f} (Hedef: {pred_fixed.sum()})")
print(f"Dinamik Beklenen Kâr Kuralı: ${net_profit(y_test.values, pred_dyn, test_cust_val):,.2f} (Hedef: {pred_dyn.sum()})")

print(f"\n--- Classification Report (Test | Dinamik Kural) ---")
print(classification_report(y_test, pred_dyn))


# ==============================================================================
# 8. OLASILIK KALİBRASYONU & DUYARLILIK ANALİZİ (%15 / %30 / %45)
# ==============================================================================
brier_oof = brier_score_loss(y_train, oof_proba)
brier_test = brier_score_loss(y_test, test_proba)
brier_naive = brier_score_loss(y_test, np.full(len(y_test), y_train.mean()))
brier_skill = 1 - (brier_test / brier_naive)

print("\n================ KALİBRASYON KONTROLÜ ================")
print(f"OOF Brier Score        : {brier_oof:.4f}")
print(f"Test Brier Score       : {brier_test:.4f} (Naive referans: {brier_naive:.4f})")
print(f"Brier Skill Score (BSS): {brier_skill:.4f}")

prob_true, prob_pred = calibration_curve(y_test, test_proba, n_bins=10, strategy="quantile")
plt.figure(figsize=(6, 5))
plt.plot([0, 1], [0, 1], "k--", label="Mükemmel Kalibrasyon")
plt.plot(prob_pred, prob_true, "o-", label=f"CatBoost (Brier={brier_test:.4f})")
plt.xlabel("Tahmin Edilen Ortalama Olasılık")
plt.ylabel("Gerçekleşen Churn Oranı")
plt.title("Test Seti Kalibrasyon Eğrisi (10 Quantile Bin)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("calibration_curve.png", dpi=300, bbox_inches="tight")
plt.show()

sens_rows = []
for r in [0.15, 0.30, 0.45]:
    oof_profits = [
        (th, net_profit(y_train.values, (oof_proba >= th).astype(int), oof_cust_val, rate=r))
        for th in np.arange(0.05, 0.71, 0.05)
    ]
    best_th_r = max(oof_profits, key=lambda x: x[1])[0]

    p_all = np.ones(len(y_test), dtype=int)
    p_f1 = (test_proba >= best_th_f1).astype(int)
    p_fix = (test_proba >= best_th_r).astype(int)
    p_dyn = ((test_proba * test_cust_val * r) > CAMPAIGN_COST).astype(int)

    sens_rows.append({
        "Ikna_Orani": f"%{int(r * 100)}",
        "Herkesi_Hedefle_$": round(net_profit(y_test.values, p_all, test_cust_val, rate=r), 2),
        "Sabit_F1_$": round(net_profit(y_test.values, p_f1, test_cust_val, rate=r), 2),
        "Sabit_Kar_Esigi": round(float(best_th_r), 2),
        "Sabit_Kar_$": round(net_profit(y_test.values, p_fix, test_cust_val, rate=r), 2),
        "Dinamik_Hedef": int(p_dyn.sum()),
        "Dinamik_Kar_$": round(net_profit(y_test.values, p_dyn, test_cust_val, rate=r), 2),
    })

sens_df = pd.DataFrame(sens_rows)
print("\n================ DUYARLILIK TABLOSU (TEST SETİ) ================")
print(sens_df.to_string(index=False))
