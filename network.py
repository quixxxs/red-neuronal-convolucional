import numpy as np

# ----------------------------
# Capas
# ----------------------------
class Dense:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(output_size, input_size) * 0.1
        self.bias = np.zeros((output_size, 1))

    def forward(self, x):
        self.input = x
        return np.dot(self.weights, self.input) + self.bias

    def backward(self, grad_output, learning_rate):
        grad_weights = np.dot(grad_output, self.input.T)
        grad_input = np.dot(self.weights.T, grad_output)
        self.weights -= learning_rate * grad_weights
        self.bias -= learning_rate * grad_output
        return grad_input

class Tanh:
    def forward(self, x):
        self.output = np.tanh(x)
        return self.output

    def backward(self, grad_output, learning_rate=None):
        return grad_output * (1 - self.output**2)

class Softmax:
    def forward(self, x):
        e_x = np.exp(x - np.max(x))
        self.output = e_x / np.sum(e_x, axis=0, keepdims=True)  # axis=0
        return self.output

    def backward(self, grad_output, learning_rate=None):
        return grad_output

class Flatten:
    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(-1, 1)

    def backward(self, grad_output, learning_rate=None):
        return grad_output.reshape(self.input_shape)

# ----------------------------
# Funciones de pérdida
# ----------------------------
def cross_entropy(y_true, y_pred):
    """
    y_true: shape (num_classes, 1) - one-hot encoded
    y_pred: shape (num_classes, 1) - softmax output
    """
    y_pred = np.clip(y_pred, 1e-12, 1-1e-12)
    loss = -np.sum(y_true * np.log(y_pred))
    return loss

def cross_entropy_prime(y_true, y_pred):
    """
    Derivada de cross-entropy con softmax
    """
    return y_pred - y_true

# ----------------------------
# Forward y Train
# ----------------------------
def predict(network, x):
    output = x
    for layer in network:
        output = layer.forward(output)
    return output

def train(network, loss, loss_prime, x_train, y_train, epochs=50, learning_rate=0.1, verbose=True):
    for e in range(epochs):
        error = 0
        for idx, (x, y) in enumerate(zip(x_train, y_train)):
            # Forward
            output = predict(network, x)
            
            # Debug en primera iteración
            if e == 0 and idx == 0:
                print(f"DEBUG - Output shape: {output.shape}, y shape: {y.shape}")
                print(f"DEBUG - Output: {output.flatten()}")
                print(f"DEBUG - y: {y.flatten()}")
            
            # Error
            batch_loss = loss(y, output)
            error += batch_loss
            
            # Debug loss
            if e == 0 and idx == 0:
                print(f"DEBUG - Loss for first sample: {batch_loss}")
            
            # Backward
            grad = loss_prime(y, output)
            for layer in reversed(network):
                grad = layer.backward(grad, learning_rate)
        
        error /= len(x_train)
        if verbose:
            print(f"Epoch {e+1}/{epochs}, error={error:.6f}")
