import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 500)

df = pd.read_csv("datasets/Churn_Modelling.csv")
drop_cols = ["RowNumber", "CustomerId", "Surname"]

df.drop(drop_cols, axis=1, inplace=True)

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

check_df(df)

def grab_col_names(dataframe, cat_th=10, car_th=20):
    cat_cols = [col for col in dataframe.columns if dataframe[col].dtypes in ["object", "category","bool"]]
    num_but_cat = [col for col in dataframe.columns if dataframe[col].nunique() < cat_th and
                   dataframe[col].dtypes not in ["object", "category","bool"]]
    cat_but_car = [col for col in dataframe.columns if dataframe[col].nunique() > car_th and
                   dataframe[col].dtypes  in ["object", "category","bool"]]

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

cat_cols, num_cols, cat_but_car = grab_col_names(df)

def cat_summary(dataframe, categorical_cols, plot=False):
    counts = dataframe[categorical_cols].value_counts()
    print(pd.DataFrame({categorical_cols: counts, "Ratio" : 100 * counts/len(dataframe)}))
    print("#" * 50)
    if plot:
        plt.figure(figsize=(8, 4))
        ax = sns.countplot(
            x=categorical_cols,
            hue=categorical_cols,
            data=dataframe,
            order=counts.index,
            palette="viridis",
            legend=False
        )

        # Çubukların üzerine adet ve yüzde ekle
        total = len(dataframe)
        for p in ax.patches:
            count = int(p.get_height())
            pct = 100 * count / total
            ax.annotate(
                f"{count}\n(%{pct:.1f})",
                (p.get_x() + p.get_width() / 2, count),
                ha="center", va="bottom", fontsize=9
            )

        plt.title(f"{categorical_cols} Dağılımı", fontsize=12, fontweight="bold")
        plt.ylabel("Adet")
        plt.xlabel(categorical_cols)
        plt.ylim(0, counts.max() * 1.15)  # Üstteki yazıların taşmaması için boşluk
        plt.tight_layout()
        plt.show()

for col in cat_cols:
    cat_summary(df, col, plot=True)

def num_summary(dataframe, numer, plot=False):
    quant = [0.01, 0.05, 0.1, 0.25, 0.50, 0.75, 0.95, 0.99]
    print(dataframe[numer].describe(quant).T)

for col in num_cols:
    num_summary(df, col)

def outlier_thresholds(dataframe, col_name, q1=0.05, q3=0.95):
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)
    interquantile_range = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * interquantile_range
    low_limit = quartile1 - 1.5 * interquantile_range
    return low_limit, up_limit


def check_outlier(dataframe, col_name, q1=0.05, q3=0.95):
    low_limit, up_limit = outlier_thresholds(dataframe, col_name, q1, q3)
    if dataframe[(dataframe[col_name] > up_limit) | (dataframe[col_name] < low_limit)].any(axis=None):
        return True
    else:
        return False


def replace_with_thresholds(dataframe, variable, q1=0.05, q3=0.95):
    low_limit, up_limit = outlier_thresholds(dataframe, variable, q1, q3)
    dataframe.loc[(dataframe[variable] < low_limit), variable] = low_limit
    dataframe.loc[(dataframe[variable] > up_limit), variable] = up_limit

for col in num_cols:
    if check_outlier(df, col):
        replace_with_thresholds(df, col)

print("\n--- AYKIRI DEĞER KONTROLÜ (SONRASI) ---")
remaining_outliers = [col for col in num_cols if check_outlier(df, col)]
print("Kalan aykırı değerli sütun sayısı:", len(remaining_outliers))

print(df.groupby(df["Balance"] == 0)["Exited"].agg(["count", "mean"]))

print(df.groupby("NumOfProducts")["Exited"].agg(["count", "mean"]))

from sklearn.metrics import recall_score
from lightgbm import LGBMClassifier

# 1. Orijinal df bozulmasın diye kopya al
df_base = df.copy()

# 2. Temel Encoding (Gender -> 0/1, Geography -> One-Hot)
df_base["Gender"] = df_base["Gender"].map({"Female": 0, "Male": 1})
df_base = pd.get_dummies(df_base, columns=["Geography"], drop_first=True, dtype=int)

# 3. Train / Test Ayrımı
X = df_base.drop("Exited", axis=1)
y = df_base["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Baseline Model Eğitimi
base_model = LGBMClassifier(
    class_weight="balanced",
    random_state=42,
    verbose=-1
)
base_model.fit(X_train, y_train)

# 5. Tahmin ve Skorlar
y_pred = base_model.predict(X_test)
y_pred_proba = base_model.predict_proba(X_test)[:, 1]

baseline_auc = roc_auc_score(y_test, y_pred_proba)
baseline_recall = recall_score(y_test, y_pred)
baseline_f1 = f1_score(y_test, y_pred)

print("==========================================")
print(f"Baseline ROC-AUC : {baseline_auc:.4f}")
print(f"Baseline Recall  : {baseline_recall:.4f}")
print(f"Baseline F1      : {baseline_f1:.4f}")
print("==========================================\n")
print(classification_report(y_test, y_pred))

#Feature engineering
df["NEW_BALANCE_SALARY_RATIO"] = df["Balance"] / (df["EstimatedSalary"] + 1)
df["NEW_IS_ZERO_BALANCE"] = (df["Balance"] == 0).astype(int)
df["Age_CAT"] = pd.cut(df["Age"],
                       bins=[0,25,40,55,100],
                       labels=["Genç","Yetişkin","Orta-Yaşlı","Yaşlı"])
df["NEW_CREDIT_SCORE_CAT"] = pd.cut(
    df["CreditScore"],
    bins=[0, 580, 700, 900],
    labels=["Düşük", "Orta", "Yüksek"]
)
df["NEW_TENURE_AGE_RATIO"] = df["Tenure"] / df["Age"]
df["NEW_HIGH_PRODUCT_RISK"] = (df["NumOfProducts"] >= 3).astype(int)
df["NEW_ACTIVE_BY_PRODUCT"] = df["IsActiveMember"] * df["NumOfProducts"]
df["NEW_PASSIVE_SINGLE_PROD"] = ((df["IsActiveMember"] == 0) & (df["NumOfProducts"] == 1)).astype(int)
df["NEW_BALANCE_PER_PRODUCT"] = df["Balance"] / df["NumOfProducts"]
df["NEW_GERMANY_INACTIVE"] = ((df["Geography"] == "Germany") & (df["IsActiveMember"] == 0)).astype(int)
df["NEW_MIDDLE_AGE_INACTIVE"] = ((df["Age"] >= 40) & (df["Age"] <= 60) & (df["IsActiveMember"] == 0)).astype(int)
df["NEW_CREDIT_PER_AGE"] = df["CreditScore"] / df["Age"]

binary_cols = [col for col in df.columns if df[col].dtype not in ["int","float"]
               and df[col].nunique() == 2]

def label_encoder(dataframe, binary_cols):
    le = LabelEncoder()
    dataframe[binary_cols] = le.fit_transform(dataframe[binary_cols])
    return dataframe

for col in binary_cols:
    label_encoder(df,col)

ohe_cols = [col for col in df.columns if 10 > df[col].nunique() > 2]

def one_hot_encoder(dataframe, ohe_cols, drop_first=True):
    return pd.get_dummies(dataframe, columns=ohe_cols,
                          drop_first=drop_first,
                          dtype="int")

df = one_hot_encoder(df, ohe_cols)

modelling_df = df.copy()

X= modelling_df.drop("Exited", axis=1)
y = modelling_df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

final_model = LGBMClassifier(
    class_weight="balanced",
    random_state=42,
    verbose=-1
)
final_model.fit(X_train, y_train)

# 2. Tahmin ve Metrikler
y_pred_final = final_model.predict(X_test)
y_pred_proba_final = final_model.predict_proba(X_test)[:, 1]

final_auc = roc_auc_score(y_test, y_pred_proba_final)
final_recall = recall_score(y_test, y_pred_final)
final_f1 = f1_score(y_test, y_pred_final)

# 3. Skorları Yazdırma
print("==========================================")
print(f"Final ROC-AUC : {final_auc:.4f}")
print(f"Final Recall  : {final_recall:.4f}")
print(f"Final F1-Score: {final_f1:.4f}")
print("==========================================\n")
print(classification_report(y_test, y_pred_final))

# 4. En Önemli 15 Değişken (Feature Importance)
feat_imp = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": final_model.feature_importances_
}).sort_values("Importance", ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(
    x="Importance",
    y="Feature",
    hue="Feature",
    data=feat_imp,
    palette="viridis",
    legend=False
)
plt.title("Final Model - En Önemli 15 Değişken", fontsize=12, fontweight="bold")
plt.xlabel("Önem Skoru")
plt.ylabel("Değişken")
plt.tight_layout()
plt.show()

from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import precision_score


lgbm = LGBMClassifier(
    class_weight="balanced",
    random_state=42,
    verbose=-1
)

param_dist = {
    "n_estimators": [100, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [3, 5, 7, -1],
    "num_leaves": [15, 31, 63],
    "min_child_samples": [10, 20, 40],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0]
}

search = RandomizedSearchCV(
    estimator=lgbm,
    param_distributions=param_dist,
    n_iter=30,
    scoring="roc_auc",
    cv=5,
    n_jobs=-1,
    random_state=42
)

search.fit(X_train, y_train)
best_model = search.best_estimator_

print("En İyi Parametreler:", search.best_params_)
print(f"CV En İyi ROC-AUC  : {search.best_score_:.4f}")

# Test seti olasılık tahminleri
y_pred_proba_tuned = best_model.predict_proba(X_test)[:, 1]
print(f"Test ROC-AUC       : {roc_auc_score(y_test, y_pred_proba_tuned):.4f}\n")

# 2. Threshold (Eşik) Optimizasyonu
thresholds = np.arange(0.30, 0.81, 0.05)
results = []

for th in thresholds:
    y_pred_th = (y_pred_proba_tuned >= th).astype(int)
    results.append({
        "Threshold": round(th, 2),
        "Precision (1)": round(precision_score(y_test, y_pred_th), 4),
        "Recall (1)": round(recall_score(y_test, y_pred_th), 4),
        "F1-Score (1)": round(f1_score(y_test, y_pred_th), 4)
    })

th_df = pd.DataFrame(results)
print("--- THRESHOLD KARŞILAŞTIRMASI ---")
print(th_df.to_string(index=False))

# 3. Seçilen Eşik ile Final Rapor (Örnek: 0.40)
best_th = 0.40
y_pred_best = (y_pred_proba_tuned >= best_th).astype(int)

print(f"\n--- SEÇİLEN EŞİK ({best_th}) İLE RAPOR ---")
print(classification_report(y_test, y_pred_best))