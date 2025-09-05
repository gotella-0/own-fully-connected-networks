"""Обучение сети на индивидуальном варианте: y = x1 - x2.

Индивидуальное задание части 2 - разность двух произвольных действительных
чисел. Цикл повторяет базовое обучение: датасет, модель, градиентный спуск,
метрики, тест на новых данных.
"""

import torch

from experiments.common import train_and_report
from fcn.data.synthetic import make_difference_dataset
from fcn.models.linear import LinearRegressor


def main():
    # БЛОК 2: подготовка данных (N = 5000, признаки от -100 до 100)
    x, y = make_difference_dataset()

    # БЛОК 3: создание модели, БЛОКИ 4-7: обучение, метрики, тест
    model = LinearRegressor()
    test = torch.tensor([
        [5.0, 7.0],      # Ожидаем: 5 - 7 = -2
        [10.0, -3.0],    # Ожидаем: 10 - (-3) = 13
        [-4.5, 2.5],     # Ожидаем: -4.5 - 2.5 = -7
        [100.0, -50.0]   # Ожидаем: 100 - (-50) = 150
    ])
    target_fn = lambda t: t[:, 0].unsqueeze(1) - t[:, 1].unsqueeze(1)
    train_and_report(model, x, y, test, target_fn)


if __name__ == "__main__":
    main()