# Bank Customer Churn Prediction & Profit-Driven Retention Strategy

End-to-end, leakage-free customer churn modeling and retention targeting study on 10,000 retail banking customers (`Churn_Modelling.csv`).

Instead of stopping at classification metrics, this project optimizes **probability calibration (`LogLoss` / `Brier Score`)** and compares fixed ML thresholds against a **customer-level Dynamic Expected Profit rule**, generating **+$64,302 (+24.5%) more test net profit** than F1-based targeting and **+$20,776 (+6.8%) more** than the best fixed profit threshold while targeting **54 fewer customers**.

---

## Key Results (Untouched Test Set — 2,000 Customers)

| Metric / Strategy | Result | Notes |
|---|---|---|
| **Test ROC-AUC** | `0.8739` | Tuned CatBoost + Top-3 FE (OOF: `0.8702`) |
| **Test PR-AUC** | `0.7284` | Positive class (churn) rate: `20.35%` |
| **Test LogLoss** | `0.3230` | OOF: `0.3289` |
| **Test Brier Score** | `0.0974` | Naive baseline: `0.1621` (**Brier Skill Score: `0.3991`**) |
| **Net Profit (Dynamic Expected Profit Rule)** | **`$326,815.15`** | **960 customers targeted** (30% retention rate scenario) |

---

## Methodology & Data Leakage Prevention

All modeling decisions were structured to prevent train-test and cross-validation leakage:

1. **Split First:** Stratified 80/20 split (`8,000` train / `2,000` test) performed before any EDA, outlier capping, or encoding.
2. **Train-Only Preprocessing:** IQR outlier limits (`5%–95%`) and One-Hot Encoding schemas are learned strictly on `train_df` and applied to `test_df`.
3. **Out-of-Fold (OOF) Decision Selection:** All threshold scans and business-rule comparisons are evaluated on 5-fold Stratified CV OOF predictions; `X_test` is evaluated once for final reporting.
4. **Calibrated Probabilities:** Class reweighting (`class_weight="balanced"`) is intentionally avoided so predicted probabilities reflect true churn risk for expected-value calculations.

---

## Exploratory Data Analysis Highlights (Train Set)

* **Non-linear product relationship:** Customers with **2 products** have the lowest churn rate (`7.38%`), whereas 1-product customers churn at `27.98%`, 3-product customers at `82.13%`, and 4-product customers at `100.00%`.
* **Account balance effect:** Customers with a positive balance churn at `24.21%` vs. `13.59%` for zero-balance accounts.

---

## Model Benchmarking (5-Fold Stratified CV)

All baseline models were evaluated on the exact same 5-fold CV split (with `StandardScaler` inside a `Pipeline` for `LogisticRegression` only):

| Model | CV ROC-AUC | CV LogLoss |
|---|---:|---:|
| Logistic Regression | `0.7628` | `0.4309` |
| XGBoost (default) | `0.8411` | `0.3833` |
| Random Forest | `0.8503` | `0.3636` |
| LightGBM | `0.8606` | `0.3423` |
| **CatBoost** | **`0.8631`** | **`0.3367`** |

CatBoost was selected as the final model family due to leading both discrimination (`ROC-AUC`) and probability quality (`LogLoss`).

---

## Evidence-Based Feature Engineering

Rather than keeping engineered variables blindly, 8 banking domain candidates were tested individually on CatBoost 5-fold CV. Five noisy or neutral features were dropped; only the **3 features** that improved both `ROC-AUC` and `LogLoss` were retained:

* `NEW_IS_ZERO_BALANCE`: Binary indicator for `Balance == 0`
* `NEW_BALANCE_PER_PRODUCT`: Account balance distributed per active product (`Balance / NumOfProducts`)
* `NEW_HIGH_PRODUCT_RISK`: Binary flag for high-churn 3+ product accounts (`NumOfProducts >= 3`)

| Feature Set (CatBoost Default) | CV ROC-AUC | CV LogLoss |
|---|---|---|
| Baseline (Raw Features) | `0.8631 ± 0.0116` | `0.3367 ± 0.0145` |
| + Top-2 Balance Features | `0.8639 ± 0.0105` | `0.3365 ± 0.0132` |
| **+ Top-3 Features (Selected)** | **`0.8645 ± 0.0112`** | **`0.3354 ± 0.0136`** |

> *Note:* Because the dataset is a compact 10-feature snapshot, the FE gain (`+0.0014` AUC) is modest and within fold standard deviation. Feature pruning kept the model lean while reducing CV variance. Hyperparameter tuning (`RandomizedSearchCV` optimizing `neg_log_loss`) pushed OOF ROC-AUC to **`0.8702`** and Test ROC-AUC to **`0.8739`**.

![Feature Importance](feature_importance.png)

---

## Probability Calibration

Expected-value decision rules depend on reliable probability estimates, not just ranking accuracy. CatBoost achieved a **Test Brier Score of `0.0974`** (`OOF: 0.0999`), reducing squared probability error by **39.9%** compared to a naive base-rate predictor (`0.1621`), without requiring post-hoc recalibration.

![Calibration Curve](calibration_curve.png)

---

## Business Impact: Fixed Thresholds vs. Dynamic Expected Profit Rule

### Illustrative Campaign Economics
* **Retention campaign cost (`C`):** `$100` per targeted customer
* **Annual customer value (`V_i`):** `max(Balance_i * 0.04, $300)`
* **Retention success rate (`r`):** `30%` (base scenario), stress-tested at `15%` and `45%`

### Customer-Level Decision Rule
Target customer `i` only when expected saved value exceeds campaign cost:

```text
p_i * V_i * r > C
```

### Strategy Comparison on Test Set (2,000 Customers, Base Scenario `r = 30%`)

| Strategy | Threshold Source | Targeted Customers | Test Net Profit | vs. Dynamic Rule |
|---|---|---:|---:|---:|
| Target Everyone | None | 2,000 | `$250,129.97` | `-$76,685.18` |
| Fixed F1 Threshold (`0.30`) | OOF Max F1 | 438 | `$262,512.67` | `-$64,302.48` |
| Fixed Profit Threshold (`0.10`) | OOF Max Profit | 1,014 | `$306,039.44` | `-$20,775.71` |
| **Dynamic Expected Profit Rule** | **Customer-Level EV > 0** | **960** | **`$326,815.15`** | **Best (`+6.8%` vs. Fixed Profit)** |

**Why ML accuracy drops while profit increases:** Under the dynamic rule, test accuracy is `0.60` and F1 is `0.42` (`Recall: 0.70`, `Precision: 0.30`). This is intentional: a zero-balance customer has a maximum expected retention value of `$90` (`$300 * 0.30`), which is below the `$100` campaign cost—skipping them saves money even when they churn. Conversely, high-balance customers are worth targeting even at lower churn probabilities.

---

## Sensitivity Analysis (Retention Rate Stress Test)

Fixed profit thresholds were re-optimized strictly on OOF predictions for each scenario:

| Retention Rate (`r`) | Target Everyone | Fixed F1 (`0.30`) | Fixed Profit (OOF Th) | Dynamic Rule (Targets) | Dynamic Lift vs. Fixed Profit |
|---|---:|---:|---:|---:|---:|
| **15% (Pessimistic)** | `$25,064.98` | `$109,356.33` | `$110,763.16` (`0.15`) | **`$127,584.75`** (`618`) | **`+15.2%`** |
| **30% (Base)** | `$250,129.97` | `$262,512.67` | `$306,039.44` (`0.10`) | **`$326,815.15`** (`960`) | **`+6.8%`** |
| **45% (Optimistic)** | `$475,194.95` | `$415,669.00` | `$516,234.51` (`0.05`) | **`$534,555.88`** (`1,158`) | **`+3.5%`** |

Notably, in the `45%` scenario, optimizing for **F1 (`$415,669`) performs `$59,526` worse than blindly targeting everyone (`$475,195`)**, demonstrating why business-aligned decision rules outperform generic classification thresholds.

---

## Limitations & Next Steps

* **Constant retention rate assumption:** The simulation assumes every targeted churner responds with the same probability `r`. Production deployment requires randomized **A/B testing** and **Uplift Modeling (CATE)** to isolate persuadable customers from sure-things and lost causes.
* **Static dataset:** The dataset lacks temporal transaction history (e.g., balance decay over the last 3–6 months), which limits model discrimination to the `~0.87` ROC-AUC ceiling.
* **Illustrative financials:** Cost and margin assumptions should be calibrated with real banking LTV/CAC figures before operational rollout.

---

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm xgboost catboost
python churn_modelling.py
```
