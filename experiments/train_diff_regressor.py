"""Обучение сети на индивидуальном варианте: y = x1 - x2.

Индивидуальное задание части 2 - разность двух произвольных действительных
чисел. Цикл повторяет базовое обучение: датасет, модель, градиентный спуск,
метрики, тест на новых данных.
"""

import torch

from fcn.data.synthetic import make_difference_dataset
from fcn.models.linear import LinearRegressor
from fcn.training.metrics import evaluate, print_metrics
from fcn.training.trainer import train


def main():
    # БЛОК 2: подготовка данных (N = 5000, признаки от -100 до 100)
    x, y = make_difference_dataset()

    # БЛОК 3: создание модели
    model = LinearRegressor()

    # БЛОКИ 4-5: обучение
    history = train(model, x, y, epochs=200, lr=0.01)

    # БЛОК 6: оценка качества модели
    with torch.no_grad():
        pred = model(x)
    print_metrics(evaluate(pred, y))

    # БЛОК 7: тестирование на новых данных
    test = torch.tensor([
        [5.0, 7.0],      # Ожидаем: 5 - 7 = -2
        [10.0, -3.0],    # Ожидаем: 10 - (-3) = 13
        [-4.5, 2.5],     # Ожидаем: -4.5 - 2.5 = -7
        [100.0, -50.0]   # Ожидаем: 100 - (-50) = 150
    ])

    with torch.no_grad():
        print("\nПрогноз сети:")
        print(model(test))
        print("\nИстинное значение:")
        print(test[:, 0].unsqueeze(1) - test[:, 1].unsqueeze(1))


if __name__ == "__main__":
    main()