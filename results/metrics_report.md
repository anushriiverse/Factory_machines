# Training metrics (2026-12-11 03:11)

- Rows: 20000, features: 139
- Model: XGBClassifier
- CV: GroupKFold(5) grouped by machine id
- **Macro-F1: 0.9669**

## Classification report

```
               precision    recall  f1-score   support

bearing_fault       0.99      0.95      0.97      3675
      healthy       0.93      0.97      0.95      5821
    imbalance       0.97      0.95      0.96      3945
    looseness       0.99      0.98      0.98      3006
 misalignment       0.97      0.97      0.97      3553

     accuracy                           0.96     20000
    macro avg       0.97      0.96      0.97     20000
 weighted avg       0.97      0.96      0.96     20000
```

## Confusion matrix

```
                    pred_bearing_fault  pred_healthy  pred_imbalance  pred_looseness  pred_misalignment
true_bearing_fault                3485           163               2              24                  1
true_healthy                        26          5657              92               3                 43
true_imbalance                       0           185            3740               0                 20
true_looseness                      15            22               0            2944                 25
true_misalignment                    0            56              21              15               3461
```

## Top 20 features (permutation importance)

```
rms_z         0.008870
o3            0.002909
o2            0.001936
env_pk_snr    0.000870
o5_snr        0.000333
o4_snr        0.000333
load_pct_z    0.000276
skew          0.000000
rms           0.000000
crest         0.000000
kurt          0.000000
o1.5          0.000000
o1_snr        0.000000
o1            0.000000
o0.5_snr      0.000000
o0.5          0.000000
clip          0.000000
p2p           0.000000
o2.5          0.000000
o4            0.000000
```
