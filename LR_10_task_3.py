import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.ensemble import ExtraTreesRegressor

if __name__ == '__main__':
    input_file = 'traffic_data.txt'


    with open(input_file, 'r') as f:
        raw_text = f.read()

    # Очищення даних від небажаних розривів рядків всередині полів
    raw_text = raw_text.replace('San \nFrancisco', 'San Francisco')
    raw_text = raw_text.replace('LA \nAngels', 'LA Angels')
    raw_text = raw_text.replace('St. \nLouis', 'St. Louis')
    raw_text = raw_text.replace('NY \nMets', 'NY Mets')

    data = []
    for line in raw_text.splitlines():
        if not line:
            continue
        items = line.strip().split(',')
        if len(items) == 5:
            data.append(items)
        else:
            pass

    data = np.array(data)

    # Перетворення рядкових даних на числові
    label_encoder = []
    X_encoded = np.empty(data.shape)

    for i, item in enumerate(data[0]):
        try:
            int(item)
            X_encoded[:, i] = data[:, i]
        except ValueError:
            le = preprocessing.LabelEncoder()
            X_encoded[:, i] = le.fit_transform(data[:, i])
            label_encoder.append(le)

    X = X_encoded[:, :-1].astype(int)
    y = X_encoded[:, -1].astype(int)

    mean_val = np.mean(y[y != -1])
    y[y == -1] = int(mean_val)

    # Розбивка даних на навчальний та тестовий набори
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=5
    )

    # Регресор на основі гранично випадкових лісів
    params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}
    regressor = ExtraTreesRegressor(**params)
    regressor.fit(X_train, y_train)

    # Обчислення характеристик ефективності регресора на тестових даних
    y_pred = regressor.predict(X_test)
    print("\n--- Оцінка регресора ---")
    print("Mean absolute error:", round(mean_absolute_error(y_test, y_pred), 2))

    # Тестування кодування на одиночному прикладі
    test_datapoint = ['Saturday', '10:20', 'Atlanta', 'no']
    test_datapoint_encoded = [-1] * len(test_datapoint)
    count = 0
    for i, item in enumerate(test_datapoint):
        try:
            test_datapoint_encoded[i] = int(item)
        except ValueError:
            test_datapoint_encoded[i] = int(label_encoder[count].transform([item])[0])
            count += 1

    test_datapoint_encoded = np.array(test_datapoint_encoded)

    # Прогнозування результату для тестової точки даних
    print("\n--- Прогноз для тестової точки --")
    print("Точка даних:", test_datapoint)
    print("Закодована точка:", test_datapoint_encoded)
    print("Predicted traffic:", int(regressor.predict([test_datapoint_encoded])[0]))