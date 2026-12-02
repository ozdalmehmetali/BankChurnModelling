# Bank Customer Churn Prediction

## Project Goal

The goal of this project is to build a machine learning model that predicts which bank customers are likely to leave, so that at-risk customers can be identified early and retention actions can be taken.

The dataset is `Churn_Modelling.csv`. The target variable is `Exited`, which indicates whether the customer left the bank (1: left, 0: stayed).

## What We Did

1. **Data preparation:** Dropped `RowNumber`, `CustomerId` and `Surname`, which carry no predictive value.
2. **Exploratory data analysis:** Examined the data structure, missing and duplicate records, and the distributions of categorical and numerical variables. Looked at how zero balance and the number of products relate to churn.
3. **Outlier handling:** Checked numerical variables using the 5th and 95th percentiles and capped values outside the limits with threshold values.
4. **Baseline model:** After basic encoding, built a reference model with LightGBM, using `class_weight="balanced"` to handle class imbalance.
5. **Feature engineering:** Created new variables such as balance-to-salary ratio, zero-balance flag, age and credit score groups, and features based on activity status and number of products.
6. **Encoding and scaling:** Applied Label Encoding and One-Hot Encoding to categorical variables and StandardScaler to numerical variables.
7. **Model and feature importance:** Retrained the model with the new features and visualized the top 15 most important variables.
8. **Hyperparameter tuning:** Used `RandomizedSearchCV` to test 30 parameter combinations with 5-fold cross-validation, optimizing ROC-AUC.
9. **Threshold analysis:** Compared decision thresholds from 0.30 to 0.80 by precision, recall and F1 on the test set. To catch more customers who are about to leave, a threshold of 0.40 was selected.

## Results

| Metric | Value |
|---|---|
| Cross-validation ROC-AUC | 0.8640 |
| Test ROC-AUC | 0.8700 |
| Precision (churned class, threshold 0.40) | 0.44 |
| Recall (churned class, threshold 0.40) | 0.84 |
| F1 (churned class, threshold 0.40) | 0.57 |
| Accuracy (threshold 0.40) | 0.75 |

At the selected threshold, the model catches 84% of the customers who left in the test set. Of the customers it flags as likely to leave, 44% actually did.
