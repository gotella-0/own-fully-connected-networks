"""Полносвязная сеть для линейной регрессии.

Архитектура полностью повторяет модель из части 2 лабораторной работы:
два полносвязных слоя без нелинейностей - `Linear(2, 1)` на входе
и `Linear(1, 1)` на выходе. Композиция двух линейных преобразований
сама является линейным преобразованием, что идеально подходит для
обучения линейных зависимостей вида y = w1*x1 + w2*x2 + b.
"""

import torch
import torch.nn as nn


class LinearRegressor(nn.Module):
    """Двухслойный полносвязный регрессор."""

    def __init__(self, n_features=2):
        super(LinearRegressor, self).__init__()
        self.hidden = nn.Linear(n_features, 1)
        self.out = nn.Linear(1, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = self.out(x)
        return x