from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import pandas as pd

# 1. Завантаження даних
df = pd.read_csv('data_multivar_nb.txt', sep=',', header=None)

# 2. Ознаки і ціль
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 3. Розподіл на тренувальні та тестові дані
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. Навчання моделей
nb = GaussianNB()
nb.fit(X_train, y_train)

svm = SVC(kernel='rbf', probability=True, random_state=42)
svm.fit(X_train, y_train)

# 5. Передбачення
y_pred_nb = nb.predict(X_test)
y_pred_svm = svm.predict(X_test)

# 6. Оцінка якості
metrics = {
    'Accuracy': [accuracy_score(y_test, y_pred_nb), accuracy_score(y_test, y_pred_svm)],
    'Precision': [precision_score(y_test, y_pred_nb, average='macro'), precision_score(y_test, y_pred_svm, average='macro')],
    'Recall': [recall_score(y_test, y_pred_nb, average='macro'), recall_score(y_test, y_pred_svm, average='macro')],
    'F1': [f1_score(y_test, y_pred_nb, average='macro'), f1_score(y_test, y_pred_svm, average='macro')],
}

results = pd.DataFrame(metrics, index=['Naive Bayes', 'SVM'])
print(results)

if len(y.unique()) == 2:
    fpr_nb, tpr_nb, _ = roc_curve(y_test, nb.predict_proba(X_test)[:, 1])
    fpr_svm, tpr_svm, _ = roc_curve(y_test, svm.predict_proba(X_test)[:, 1])
    auc_nb = roc_auc_score(y_test, nb.predict_proba(X_test)[:, 1])
    auc_svm = roc_auc_score(y_test, svm.predict_proba(X_test)[:, 1])

    plt.plot(fpr_nb, tpr_nb, 'b-', label='Naive Bayes AUC: %.3f' % auc_nb)
    plt.plot(fpr_svm, tpr_svm, 'r-', label='SVM AUC: %.3f' % auc_svm)
    plt.plot([0,1],[0,1],'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.show()
