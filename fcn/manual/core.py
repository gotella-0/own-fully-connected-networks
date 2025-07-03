"""Общий прямой проход для двухслойных сетей с весами, заданными вручную."""

import torch

from fcn.activation import apply_step, step


def predict(W_hidden, W_out, b_hidden, b_out, features):
    """Двухслойный прямой проход с ступенчатой активацией.

    W_hidden - матрица весов скрытого слоя, W_out - веса выходного нейрона,
    b_hidden/b_out - смещения, features - кортеж входных значений.
    Возвращает (h_raw, h, y_raw, y).
    """
    x = torch.tensor(features)

    # Скрытый слой
    h_raw = torch.mv(W_hidden, x) + b_hidden
    h = apply_step(h_raw)

    # Выходной слой
    y_raw = torch.dot(W_out, h) + b_out
    y = step(y_raw)

    return h_raw, h, y_raw, y