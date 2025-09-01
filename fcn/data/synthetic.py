"""Синтетический датасет с детерминированной целевой зависимостью.

Генерируются случайные признаки в диапазоне [-100, 100], целевые переменные
вычисляются по заданной линейной формуле. Наличие известной зависимости
позволяет объективно оценить, насколько сеть выявила скрытую закономерность.
"""

import torch


def make_sum_dataset(n=5000, lower=-100.0, upper=100.0, seed=None):
    """Датасет для задачи суммы: y = x1 + 0.5*x2 + 2.

    При указанном seed генерация становится воспроизводимой.
    """
    if seed is not None:
        torch.manual_seed(seed)
    x = torch.rand(n, 2) * (upper - lower) + lower
    y = x[:, 0].unsqueeze(1) + 0.5 * x[:, 1].unsqueeze(1) + 2
    return x, y


def make_difference_dataset(n=5000, lower=-100.0, upper=100.0, seed=None):
    """Датасет для индивидуального варианта: y = x1 - x2.

    При указанном seed генерация становится воспроизводимой.
    """
    if seed is not None:
        torch.manual_seed(seed)
    x = torch.rand(n, 2) * (upper - lower) + lower
    y = x[:, 0].unsqueeze(1) - x[:, 1].unsqueeze(1)
    return x, y