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
        tmp = np.exp(input)
        self.output = tmp / np.sum(tmp)
        return self.output
    
    def backward(self, output_gradient, learning_rate):
        # This version is faster than the one presented in the video
        n = np.size(self.output)
        return np.dot((np.identity(n) - self.output.T) * self.output, output_gradient)
        # Original formula:
        # tmp = np.tile(self.output, n)
        # return np.dot(tmp * (np.identity(n) - np.transpose(tmp)), output_gradient)