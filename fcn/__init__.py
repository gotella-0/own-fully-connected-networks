"""Fully Connected Networks - пакет лабораторной работы №6."""

from fcn.models.linear import LinearRegressor
from fcn.training.metrics import evaluate, print_metrics
from fcn.training.trainer import train

__version__ = "0.1.0"
__all__ = ["LinearRegressor", "evaluate", "print_metrics", "train"]