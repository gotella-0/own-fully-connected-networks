"""Общий цикл обучения и проверки для экспериментальных скриптов.

Позволяет сценариям части 2 не дублировать последовательность:
обучение градиентным спуском, вывод метрик, проверка на новых данных.
"""

import torch

from fcn.training.metrics import evaluate, print_metrics
from fcn.training.trainer import train


def train_and_report(model, x, y, test_points, target_fn, epochs=200, lr=0.01):
    """Обучает модель, печатает метрики качества и проверяет на новых точках.

    target_fn - функция, вычисляющая истинные значения по test_points.
    """
    history = train(model, x, y, epochs=epochs, lr=lr)

    with torch.no_grad():
        pred = model(x)
    print_metrics(evaluate(pred, y))

    with torch.no_grad():
        print("\nПрогноз сети:")
        print(model(test_points))
        print("\nИстинное значение:")
        print(target_fn(test_points))

    return history