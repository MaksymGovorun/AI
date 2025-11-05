import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# --- 1. Генерація даних ---
m = 100


# Використовуємо СКОРИГОВАНІ формули :
print("Використовуються скориговані формули для Варіанту 8 через одруківку в інструкції.")
X = np.linspace(-3, 3, m).reshape(-1, 1)
y = (2 * np.sin(X.ravel()) + 3 + np.random.uniform(-0.5, 0.5, m))

# --- 2. Побудова моделі лінійної регресії ---
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_lin_pred = lin_reg.predict(X)

# --- 3. Побудова моделі поліноміальної регресії ---
# Створення поліноміальних ознак
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)

# Вивід значень, як вимагає інструкція
print(f"\nПерший елемент X[0]: {X[0]}")
print(f"Перший елемент X_poly[0] (x, x^2): {X_poly[0]}")

# Навчання поліноміальної моделі
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
poly_intercept = poly_reg.intercept_
poly_coeffs = poly_reg.coef_

# Створення даних для плавного графіка полінома
X_new = np.linspace(-3, 3, m).reshape(-1, 1)
X_new_poly = poly_features.transform(X_new)
y_poly_pred = poly_reg.predict(X_new_poly)

# --- 4. Оцінка якості та вивід рівнянь ---
print("\n--- Рівняння та якість (Завдання 8.2) ---")

# Математична модель (генератор, скоригована)
print("\nМатематична модель (генератор):")
print("y = 2 * sin(x1) + 3 + uniform_noise(-0.5, 0.5)")

# Отримана модель регресії (прогноз)
print("\nОтримана модель регресії (прогноз, d=2):")
print(f"y_pred = {poly_coeffs[1]:.4f} * x1^2 + {poly_coeffs[0]:.4f} * x1 + {poly_intercept:.4f}")

# Метрики якості
r2_linear = r2_score(y, y_lin_pred)
r2_poly = r2_score(y, poly_reg.predict(X_poly))
print(f"\nR2 Score (Linear): {r2_linear:.4f}")
print(f"R2 Score (Polynomial d=2): {r2_poly:.4f}")

# --- 5. Візуалізація ---
plt.figure(figsize=(10, 6))
# Графік даних (крапки)
plt.scatter(X, y, color='blue', s=10, label="Згенеровані дані")
# Графік лінійної регресії
plt.plot(X, y_lin_pred, color='red', linewidth=2, label="Лінійна регресія")
# Графік поліноміальної регресії (лінія)
plt.plot(X_new, y_poly_pred, color='green', linewidth=3, label="Поліноміальна регресія")
plt.xlabel("x1")
plt.ylabel("y")
plt.legend()
plt.title("Лінійна та Поліноміальна регресія")
plt.show()