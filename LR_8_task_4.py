import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

# Завантаження даних
diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

print(f"Завантажено 'diabetes' dataset: {X.shape[0]} записів, {X.shape[1]} ознак.")

# Поділ даних: test_size = 0.5, random_state = 0
Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.5, random_state=0)

# Створення моделі лінійної регресії
regr = linear_model.LinearRegression()

# Тренування моделі
regr.fit(Xtrain, ytrain)

# Прогноз по тестовій вибірці
ypred = regr.predict(Xtest)

# Розрахунок коефіцієнтів та показників
print("\n--- Показники моделі ---")
print('Коефіцієнти регресії: \n', regr.coef_)
print('\nПерехоплення: \n', regr.intercept_)

r2 = r2_score(ytest, ypred)
mae = mean_absolute_error(ytest, ypred)
mse = mean_squared_error(ytest, ypred)

print(f"\nКоефіцієнт кореляції R2: {r2:.4f}")
print(f"Середня абсолютна помилка (MAE): {mae:.4f}")
print(f"Середньоквадратична помилка (MSE): {mse:.4f}")

# Побудова графіка
fig, ax = plt.subplots()
ax.scatter(ytest, ypred, edgecolors=(0, 0, 0))
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=4)
ax.set_xlabel('Виміряно')
ax.set_ylabel('Передбачено')
plt.title('Регресія')
plt.show()