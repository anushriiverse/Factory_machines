# Training metrics (2026-12-11 02:05)

- Rows: 20000, features: 139
- Model: HistGradientBoostingClassifier (class_weight=balanced)
- CV: GroupKFold(5) grouped by machine id
- **Macro-F1: 0.9657**

## Classification report

```
               precision    recall  f1-score   support

bearing_fault       0.99      0.95      0.97      3675
      healthy       0.93      0.97      0.95      5821
    imbalance       0.97      0.95      0.96      3945
    looseness       0.98      0.98      0.98      3006
 misalignment       0.97      0.97      0.97      3553

     accuracy                           0.96     20000
    macro avg       0.97      0.96      0.97     20000
 weighted avg       0.96      0.96      0.96     20000
```

## Confusion matrix

```
                    pred_bearing_fault  pred_healthy  pred_imbalance  pred_looseness  pred_misalignment
true_bearing_fault                3486           163               2              23                  1
true_healthy                        32          5632             102               9                 46
true_imbalance                       0           178            3747               0                 20
true_looseness                      17            29               0            2935                 25
true_misalignment                    0            54              21              16               3462
```

## Top 20 features (permutation importance)

```
n_harm_z         0.032881
env_pk_snr       0.021246
rms_z            0.015610
o3               0.007036
o1_snr_z         0.006743
o4_snr           0.005660
harm_1_z         0.005015
env_rms_ratio    0.004615
o2               0.004523
o2_z             0.004364
o2_snr_z         0.004207
entropy_z        0.003027
r2_1_z           0.002972
o0.5_snr         0.002865
r3_1             0.002613
entropy          0.002476
o2_snr           0.002261
load_pct_z       0.002201
kurt             0.002200
frac_1x_z        0.001912
```
