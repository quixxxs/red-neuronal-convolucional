import numpy as np
from layer import Layer
from activation import Activation

class Tanh():
    def forward(self, x):
        self.output = np.tanh(x)
        #print(self.output)
        return self.output

    def backward(self, output_gradient, learning_rate):
        #print(output_gradient * (1 - self.output**2))
        return output_gradient * (1 - self.output**2)

class Sigmoid():
    def forward(self, x):
        self.output = 1 / (1 + np.exp(-x))
        return self.output

    def backward(self, output_gradient, learning_rate):
        return output_gradient * (self.output * (1 - self.output))
    
class Softmax(Layer):
    def forward(self, input):
        # input: shape (num_classes, 1)
        e_x = np.exp(input - np.max(input))  # previene overflow
        self.output = e_x / np.sum(e_x, keepdims=True)  # mantiene shape (num_classes,1)
        return self.output

    def backward(self, output_gradient, learning_rate=None):
        # Si estás usando cross-entropy, el gradiente ya es y_pred - y_true
        # Por lo tanto, solo devolvemos el gradiente tal cual:
        return output_gradient
