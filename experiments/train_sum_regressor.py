"""Обучение сети на задаче суммы: y = x1 + 0.5*x2 + 2.

Полный цикл часть 2: генерация датасета, построение модели, обучение
градиентным спуском, оценка метрик и тест на новых данных.
"""

import torch

from fcn.data.synthetic import make_sum_dataset
from fcn.models.linear import LinearRegressor
from fcn.training.metrics import evaluate, print_metrics
from fcn.training.trainer import train


def main():
    # БЛОК 2: подготовка данных (N = 5000, признаки от -100 до 100)
    x, y = make_sum_dataset()

    # БЛОК 3: создание модели
    model = LinearRegressor()

    # БЛОК 4-5: функция потерь и оптимизатор внутри цикла обучения
    history = train(model, x, y, epochs=200, lr=0.01)

    # БЛОК 6: оценка качества модели
    with torch.no_grad():
        pred = model(x)
    print_metrics(evaluate(pred, y))

    # БЛОК 7: тестирование на новых данных
    test = torch.tensor([
        [5.0, 7.0],
        [10.0, -3.0],
        [-4.5, 2.5],
        [100.0, -50.0]
    ])

    with torch.no_grad():
        print("\nПрогноз сети:")
        print(model(test))
        print("\nИстинное значение:")
        print(test[:, 0].unsqueeze(1) + 0.5 * test[:, 1].unsqueeze(1) + 2)


if __name__ == "__main__":
    main()