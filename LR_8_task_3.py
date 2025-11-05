import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import warnings

warnings.filterwarnings('ignore')

# --- 1. Генерація даних ---
m = 100
X = np.linspace(-3, 3, m).reshape(-1, 1)
y = (2 * np.sin(X.ravel()) + 3 + np.random.uniform(-0.5, 0.5, m))


# --- 2. Функція для побудови кривих навчання
def plot_learning_curves(model, X, y):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=10)
    train_errors, val_errors = [], []

    for m_size in range(1, len(X_train)):
        model.fit(X_train[:m_size], y_train[:m_size])

        y_train_predict = model.predict(X_train[:m_size])
        y_val_predict = model.predict(X_val)

        train_errors.append(mean_squared_error(y_train_predict, y_train[:m_size]))
        val_errors.append(mean_squared_error(y_val_predict, y_val))

    plt.plot(np.sqrt(train_errors), "r-+", linewidth=2, label="Навчальний набір (train)")
    plt.plot(np.sqrt(val_errors), "b-", linewidth=3, label="Перевірочний набір (val)")
    plt.xlabel("Розмір навчального набору")
    plt.ylabel("RMSE")
    plt.legend()
    plt.ylim([0, 2])


# --- 3. Побудова кривих для Лінійної регресії ---
print("Будуються криві навчання для Лінійної регресії...")
lin_reg = LinearRegression()
plt.figure(figsize=(10, 6))
plot_learning_curves(lin_reg, X, y)
plt.title("Завдання 8.3: Криві навчання (Лінійна регресія)")
plt.show()

# --- 4. Побудова кривих для Поліноміальної регресії  ---
print("Будуються криві навчання для Поліноміальної регресії (d=10)...")
polynomial_regression_10 = Pipeline([
    ("poly_features", PolynomialFeatures(degree=10, include_bias=False)),
    ("lin_reg", LinearRegression()),
])
plt.figure(figsize=(10, 6))
plot_learning_curves(polynomial_regression_10, X, y)
plt.title("Завдання 8.3: Криві навчання (Поліном d=10)")
plt.ylim([0, 2.5])
plt.show()

# --- 5. Побудова кривих для Поліноміальної регресії ---
print("Будуються криві навчання для Поліноміальної регресії (d=2)...")
polynomial_regression_2 = Pipeline([
    ("poly_features", PolynomialFeatures(degree=2, include_bias=False)),
    ("lin_reg", LinearRegression()),
])
plt.figure(figsize=(10, 6))
plot_learning_curves(polynomial_regression_2, X, y)
plt.title("Криві навчання (Поліном d=2)")
plt.show()
