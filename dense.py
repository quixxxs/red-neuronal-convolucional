from layer import Layer
import numpy as np 

class Dense(Layer):
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(output_size, input_size)*0.01
        self.bias = np.zeros((output_size, 1))

    def forward(self, input):
        self.input = input.reshape(-1, 1)
        return np.dot(self.weights, self.input) + self.bias

    def backward(self, output_gradient, learning_rate):
        output_gradient = output_gradient.reshape(-1, 1)
        weights_gradient = np.dot(output_gradient, self.input.T)
        input_gradient = np.dot(self.weights.T, output_gradient)
        self.weights -= learning_rate * weights_gradient
        self.bias -= learning_rate * output_gradient
        return input_gradient