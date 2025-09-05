"""Обучение сети на задаче суммы: y = x1 + 0.5*x2 + 2.

Полный цикл часть 2: генерация датасета, построение модели, обучение
градиентным спуском, оценка метрик и тест на новых данных.
"""

import torch

from experiments.common import train_and_report
from fcn.data.synthetic import make_sum_dataset
from fcn.models.linear import LinearRegressor


def main():
    # БЛОК 2: подготовка данных (N = 5000, признаки от -100 до 100)
    x, y = make_sum_dataset()

    # БЛОК 3: создание модели, БЛОКИ 4-7: обучение, метрики, тест
    model = LinearRegressor()
    test = torch.tensor([
        [5.0, 7.0],
        [10.0, -3.0],
        [-4.5, 2.5],
        [100.0, -50.0]
    ])
    target_fn = lambda t: t[:, 0].unsqueeze(1) + 0.5 * t[:, 1].unsqueeze(1) + 2
    train_and_report(model, x, y, test, target_fn)


if __name__ == "__main__":
    main()