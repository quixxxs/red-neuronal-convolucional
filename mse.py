import numpy as np

# ----------------------
# Función de pérdida MSE (opcional)
# ----------------------
def mse(y_true, y_pred):
    return np.mean(np.power(y_true - y_pred, 2))

def mse_prime(y_true, y_pred):
    return 2 * (y_pred - y_true) / np.size(y_true)

# ----------------------
# Pérdida para clasificación binaria (opcional)
# ----------------------
def binary_cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1. - 1e-12)  # evitar log(0)
    return np.mean(-y_true * np.log(y_pred) - (1 - y_true) * np.log(1 - y_pred))

def binary_cross_entropy_prime(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1. - 1e-12)
    return ((1 - y_true) / (1 - y_pred) - y_true / y_pred) / np.size(y_true)

# ----------------------
# Pérdida para clasificación multiclase con Softmax
# y_true debe ser one-hot encoded
# ----------------------
def categorical_cross_entropy(y_true, y_pred):
    """
    y_true: shape (num_classes, 1)
    y_pred: shape (num_classes, 1)
    """
    y_pred = np.clip(y_pred, 1e-12, 1. - 1e-12)  # evitar log(0)
    return -np.sum(y_true * np.log(y_pred))

def categorical_cross_entropy_prime(y_true, y_pred):
    """
    Gradiente de cross-entropy con Softmax
    dL/dy_pred = y_pred - y_true
    """
    return y_pred - y_true
