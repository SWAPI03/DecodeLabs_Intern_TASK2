# Fraud Detection — Results Report

Pipeline run completed in 100.1 seconds.

## Model Comparison

|                     |   precision |   recall |   f1_score |   roc_auc |   average_precision |
|:--------------------|------------:|---------:|-----------:|----------:|--------------------:|
| Random Forest       |      0.8    |     0.48 |     0.6    |    0.8756 |              0.5286 |
| Logistic Regression |      0.2222 |     0.56 |     0.3182 |    0.848  |              0.4948 |

## Best Hyperparameters

- **Logistic Regression:** {'C': 10, 'max_iter': 1000, 'solver': 'lbfgs'}
- **Random Forest:** {'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 200}

## Notes

Accuracy was intentionally excluded from the headline metrics because the dataset is highly imbalanced (~1.7% fraud). Precision, Recall, F1, and ROC-AUC give a far more honest picture of minority-class detection performance.