import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.preprocessing import PolynomialFeatures

# Вхідний файл
input_file = 'data_multivar_regr.txt'

# Завантаження даних
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Розбивка даних на навчальний та тестовий набори (80% / 20%)
num_training = int(0.8 * len(X))
num_test = len(X) - num_training

X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

# --- 1. Лінійна регресія ---
# Створення та навчання моделі
linear_regressor = linear_model.LinearRegression()
linear_regressor.fit(X_train, y_train)

# Прогнозування результату
y_test_pred_linear = linear_regressor.predict(X_test)

# Оцінка якості лінійної регресії
print("--- Оцінка якості (Лінійна регресія, Завдання 7.3) ---")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred_linear), 2))
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred_linear), 2))
print("Median absolute error =", round(sm.median_absolute_error(y_test, y_test_pred_linear), 2))
print("Explain variance score =", round(sm.explained_variance_score(y_test, y_test_pred_linear), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred_linear), 2))

# --- 2. Поліноміальна регресія (ступінь 10) ---
# Створення поліноміальних ознак
polynomial = PolynomialFeatures(degree=10)
X_train_transformed = polynomial.fit_transform(X_train)

# Створення та навчання поліноміальної моделі
poly_linear_model = linear_model.LinearRegression()
poly_linear_model.fit(X_train_transformed, y_train)

# --- 3. Прогноз для окремої точки ---
datapoint = [[7.75, 6.35, 5.56]]

# Перетворення точки.
# ПРИМІТКА: Використовуємо .transform() а не .fit_transform(),
# оскільки 'polynomial' вже навчений (fit) на X_train.
poly_datapoint = polynomial.transform(datapoint)

# Вивід прогнозів
print("\n--- Прогноз для точки [7.75, 6.35, 5.56] ---")
print("Прогноз (Лінійна регресія):", linear_regressor.predict(datapoint))
print("Прогноз (Поліноміальна регресія d=10):", poly_linear_model.predict(poly_datapoint))
print("(Очікуване значення близьке до 41.35 [cite: 130])")

# Оцінка поліноміальної моделі на тестових даних
y_test_pred_poly = poly_linear_model.predict(polynomial.transform(X_test))
print("\n--- Оцінка якості (Поліноміальна регресія d=10) ---")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred_poly), 2))
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred_poly), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred_poly), 2))