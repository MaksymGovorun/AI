import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

def visualize_classifier(classifier, X, y, title=''):
    # Визначення меж для сітки
    min_x, max_x = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    min_y, max_y = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    # Встановлення кроку сітки
    mesh_step_size = 0.01

    # Створення сітки
    x_vals, y_vals = np.meshgrid(np.arange(min_x, max_x, mesh_step_size),
                                 np.arange(min_y, max_y, mesh_step_size))

    # Запуск класифікатора на сітці
    output = classifier.predict(np.c_[x_vals.ravel(), y_vals.ravel()])
    output = output.reshape(x_vals.shape)

    # Створення кольорового графіка
    plt.figure()
    plt.pcolormesh(x_vals, y_vals, output, cmap=plt.cm.gray, shading='auto')

    # Відображення навчальних точок
    plt.scatter(X[:, 0], X[:, 1], c=y, s=75, edgecolors='black',
                linewidth=1, cmap=plt.cm.Paired)

    # Налаштування графіка
    plt.xlim(x_vals.min(), x_vals.max())
    plt.ylim(y_vals.min(), y_vals.max())
    plt.title(title)
    plt.xticks(())
    plt.yticks(())



if __name__ == '__main__':

    classifier_types = ['rf', 'erf']

    # Завантаження вхідних даних
    input_file = 'data_random_forests.txt'
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]

    # Розбиття вхідних даних на три класи
    class_0 = np.array(X[y == 0])
    class_1 = np.array(X[y == 1])
    class_2 = np.array(X[y == 2])

    # Візуалізація вхідних даних
    plt.figure()
    plt.scatter(class_0[:, 0], class_0[:, 1], s=75,
                facecolors='white', edgecolors='black',
                linewidth=1, marker='s', label='Class-0')
    plt.scatter(class_1[:, 0], class_1[:, 1], s=75,
                facecolors='white', edgecolors='black',
                linewidth=1, marker='o', label='Class-1')
    plt.scatter(class_2[:, 0], class_2[:, 1], s=75,
                facecolors='white', edgecolors='black',
                linewidth=1, marker='^', label='Class-2')
    plt.title('Вхідні дані')
    plt.legend()

    # Розбивка даних на навчальний та тестовий набори
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=5
    )

    # Параметри для класифікаторів
    params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}

    for classifier_type in classifier_types:
        print(f"\n--- Виконується класифікатор типу: {classifier_type} ---")

        if classifier_type == 'rf':
            classifier = RandomForestClassifier(**params)
            plot_title_prefix = 'Random Forest'
        else:
            classifier = ExtraTreesClassifier(**params)
            plot_title_prefix = 'Extra Trees'

        # Навчання класифікатора
        classifier.fit(X_train, y_train)
        visualize_classifier(classifier, X_train, y_train, f'{plot_title_prefix}: Training dataset')

        # Прогноз на тестових даних
        y_test_pred = classifier.predict(X_test)
        visualize_classifier(classifier, X_test, y_test, f'{plot_title_prefix}: Test dataset')

        # Оцінка роботи класифікатора
        class_names = ['Class-0', 'Class-1', 'Class-2']
        print("\n" + "#" * 40)
        print(f"\n{plot_title_prefix} performance on training dataset\n")
        print(classification_report(y_train, classifier.predict(X_train), target_names=class_names))
        print("#" * 40 + "\n")

        print("#" * 40)
        print(f"\n{plot_title_prefix} performance on test dataset\n")
        print(classification_report(y_test, y_test_pred, target_names=class_names))
        print("#" * 40 + "\n")

        # Обчислення мір достовірності (confidence)
        test_datapoints = np.array([[5, 5], [3, 6], [6, 4], [7, 2], [4, 4], [5, 2]])

        print("\nConfidence measure:")
        for datapoint in test_datapoints:
            probabilities = classifier.predict_proba([datapoint])[0]
            predicted_class = 'Class-' + str(np.argmax(probabilities))
            print('\nDatapoint:', datapoint)
            print('Probabilities:', probabilities)
            print('Predicted class:', predicted_class)

        # Візуалізація тестових точок
        visualize_classifier(classifier, test_datapoints,
                             [0] * len(test_datapoints),
                             f'{plot_title_prefix}: Test datapoints')

    plt.show()