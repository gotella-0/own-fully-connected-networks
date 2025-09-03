"""Метрики качества предсказаний регрессионной модели."""

import torch


def evaluate(pred, y):
    """Вычисляет набор метрик качества по предсказаниям и истинным значениям.

    Метрики: MSE, RMSE, MAE, MAPE, Accuracy (100% - MAPE) и R^2.
    Вычисления идут без отслеживания градиентов.
    """
    with torch.no_grad():
        mse = torch.mean((pred - y) ** 2).item()
        rmse = torch.sqrt(torch.mean((pred - y) ** 2)).item()
        mae = torch.mean(torch.abs(pred - y)).item()

        eps = 1e-8  # предохраняет деление на ноль
        mape = torch.mean(torch.abs((y - pred) / (y + eps))).item() * 100
        accuracy = 100 - mape

        ss_res = torch.sum((y - pred) ** 2)
        ss_tot = torch.sum((y - torch.mean(y)) ** 2)
        if ss_tot.item() == 0.0:
            # У константных целевых значений дисперсия нулевая: R^2 не определён.
            r2 = 1.0 if ss_res.item() == 0.0 else float("nan")
        else:
            r2 = (1 - ss_res / ss_tot).item()

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
        "Accuracy": accuracy,
        "R2": r2,
    }


def print_metrics(metrics):
    """Печатает метрики качества в читаемом виде."""
    print("\n================ Метрики ================")
    print(f"MSE:   {metrics['MSE']:.6f}")
    print(f"RMSE:  {metrics['RMSE']:.6f}")
    print(f"MAE:   {metrics['MAE']:.6f}")
    print(f"MAPE:  {metrics['MAPE']:.4f}%")
    print(f"Accuracy: {metrics['Accuracy']:.2f}%")
    print(f"R^2:   {metrics['R2']:.6f}")