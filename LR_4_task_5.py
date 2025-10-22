import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score, roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Завантаження даних
df = pd.read_csv('data_metrics.csv')
df.head()

# Поріг
thresh = 0.5
df['predicted_RF'] = (df.model_RF >= thresh).astype('int')
df['predicted_LR'] = (df.model_LR >= thresh).astype('int')
df.head()

# === Визначення функцій ===
def find_TP(y_true, y_pred):
    # True Positive
    return sum((y_true == 1) & (y_pred == 1))

def find_FN(y_true, y_pred):
    # False Negative
    return sum((y_true == 1) & (y_pred == 0))

def find_FP(y_true, y_pred):
    # False Positive
    return sum((y_true == 0) & (y_pred == 1))

def find_TN(y_true, y_pred):
    # True Negative
    return sum((y_true == 0) & (y_pred == 0))

print('TP:', find_TP(df.actual_label.values, df.predicted_RF.values))
print('FN:', find_FN(df.actual_label.values, df.predicted_RF.values))
print('FP:', find_FP(df.actual_label.values, df.predicted_RF.values))
print('TN:', find_TN(df.actual_label.values, df.predicted_RF.values))


# === Функція для створення матриці плутанини ===
def find_conf_matrix_values(y_true, y_pred):
    TP = find_TP(y_true, y_pred)
    FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred)
    TN = find_TN(y_true, y_pred)
    return TP, FN, FP, TN


def hovorun_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP],
                     [FN, TP]])


assert np.array_equal(hovorun_confusion_matrix(df.actual_label.values, df.predicted_RF.values),
                      confusion_matrix(df.actual_label.values, df.predicted_RF.values)), 'hovorun_confusion_matrix() is not correct for RF'

assert np.array_equal(hovorun_confusion_matrix(df.actual_label.values, df.predicted_LR.values),
                      confusion_matrix(df.actual_label.values, df.predicted_LR.values)), 'hovorun_confusion_matrix() is not correct for LR'


# === Accuracy ===
def hovorun_accuracy_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + TN + FP + FN)


assert hovorun_accuracy_score(df.actual_label.values, df.predicted_RF.values) == accuracy_score(df.actual_label.values, df.predicted_RF.values)
assert hovorun_accuracy_score(df.actual_label.values, df.predicted_LR.values) == accuracy_score(df.actual_label.values, df.predicted_LR.values)

print('Accuracy RF: %.3f' % (hovorun_accuracy_score(df.actual_label.values, df.predicted_RF.values)))
print('Accuracy LR: %.3f' % (hovorun_accuracy_score(df.actual_label.values, df.predicted_LR.values)))


# === Recall ===
def hovorun_recall_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN)


assert hovorun_recall_score(df.actual_label.values, df.predicted_RF.values) == recall_score(df.actual_label.values, df.predicted_RF.values)
assert hovorun_recall_score(df.actual_label.values, df.predicted_LR.values) == recall_score(df.actual_label.values, df.predicted_LR.values)

print('Recall RF: %.3f' % (hovorun_recall_score(df.actual_label.values, df.predicted_RF.values)))
print('Recall LR: %.3f' % (hovorun_recall_score(df.actual_label.values, df.predicted_LR.values)))


# === Precision ===
def hovorun_precision_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP)


assert hovorun_precision_score(df.actual_label.values, df.predicted_RF.values) == precision_score(df.actual_label.values, df.predicted_RF.values)
assert hovorun_precision_score(df.actual_label.values, df.predicted_LR.values) == precision_score(df.actual_label.values, df.predicted_LR.values)

print('Precision RF: %.3f' % (hovorun_precision_score(df.actual_label.values, df.predicted_RF.values)))
print('Precision LR: %.3f' % (hovorun_precision_score(df.actual_label.values, df.predicted_LR.values)))


# === F1 Score ===
def hovorun_f1_score(y_true, y_pred):
    recall = hovorun_recall_score(y_true, y_pred)
    precision = hovorun_precision_score(y_true, y_pred)
    if (precision + recall) == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)

# Порівняння з sklearn з допуском похибки
assert np.isclose(hovorun_f1_score(df.actual_label.values, df.predicted_RF.values),
                  f1_score(df.actual_label.values, df.predicted_RF.values)), 'hovorun_f1_score failed on RF'

assert np.isclose(hovorun_f1_score(df.actual_label.values, df.predicted_LR.values),
                  f1_score(df.actual_label.values, df.predicted_LR.values)), 'hovorun_f1_score failed on LR'

print('F1 RF: %.3f' % (hovorun_f1_score(df.actual_label.values, df.predicted_RF.values)))
print('F1 LR: %.3f' % (hovorun_f1_score(df.actual_label.values, df.predicted_LR.values)))



# === Порівняння для різних порогів ===
print('\nScores with threshold = 0.5')
print('Accuracy RF: %.3f' % hovorun_accuracy_score(df.actual_label.values, df.predicted_RF.values))
print('Recall RF: %.3f' % hovorun_recall_score(df.actual_label.values, df.predicted_RF.values))
print('Precision RF: %.3f' % hovorun_precision_score(df.actual_label.values, df.predicted_RF.values))
print('F1 RF: %.3f' % hovorun_f1_score(df.actual_label.values, df.predicted_RF.values))

print('\nScores with threshold = 0.25')
df['pred_RF_025'] = (df.model_RF >= 0.25).astype('int')
print('Accuracy RF: %.3f' % hovorun_accuracy_score(df.actual_label.values, df.pred_RF_025.values))
print('Recall RF: %.3f' % hovorun_recall_score(df.actual_label.values, df.pred_RF_025.values))
print('Precision RF: %.3f' % hovorun_precision_score(df.actual_label.values, df.pred_RF_025.values))
print('F1 RF: %.3f' % hovorun_f1_score(df.actual_label.values, df.pred_RF_025.values))


# === ROC-криві та AUC ===
fpr_RF, tpr_RF, thresholds_RF = roc_curve(df.actual_label.values, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(df.actual_label.values, df.model_LR.values)

auc_RF = roc_auc_score(df.actual_label.values, df.model_RF.values)
auc_LR = roc_auc_score(df.actual_label.values, df.model_LR.values)

plt.plot(fpr_RF, tpr_RF, 'r-', label=f'RF AUC: {auc_RF:.3f}')
plt.plot(fpr_LR, tpr_LR, 'b-', label=f'LR AUC: {auc_LR:.3f}')
plt.plot([0,1], [0,1], 'k--', label='random')
plt.plot([0,0,1,1], [0,1,1,1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.show()
