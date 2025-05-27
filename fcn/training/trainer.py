"""Цикл градиентного спуска для обучения полносвязных сетей.

Каждая эпоха повторяет три ключевых этапа обучения:
1. optimizer.zero_grad()  - обнуление градиентов, накопленных ранее;
2. loss.backward()        - обратное распространение ошибки;
3. optimizer.step()       - шаг обновления весов.
"""

import torch


def train(model, x, y, epochs=200, lr=0.01):
    """Обучает модель на данных (x, y) методом градиентного спуска.

    Возвращает список значений функции потерь по каждой эпохе.
    """
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        history.append(loss.item())

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, loss = {loss.item():.6f}")

    return history