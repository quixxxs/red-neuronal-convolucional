import numpy as np
from scipy import signal
from layer import Layer

class Convolutional(Layer):
    def __init__(self, input_shape, kernel_size, depth):
        """
        input_shape: (depth, height, width)
        kernel_size: int
        depth: número de filtros
        """
        self.input_depth, self.input_height, self.input_width = input_shape
        self.depth = depth
        self.kernel_size = kernel_size

        # Salida de la conv: (depth, H_out, W_out)
        self.output_height = self.input_height - kernel_size + 1
        self.output_width = self.input_width - kernel_size + 1
        self.output_shape = (self.depth, self.output_height, self.output_width)

        # Inicializar kernels y bias
        self.kernels = np.random.randn(depth, self.input_depth, kernel_size, kernel_size) * 0.01
        self.biases = np.random.randn(depth) * 0.01

    def forward(self, input):
        """
        input: np.array (input_depth, H, W)
        output: np.array (depth, H_out, W_out)
        """
        self.input = input
        self.output = np.zeros(self.output_shape)

        for i in range(self.depth):
            for j in range(self.input_depth):
                self.output[i] += signal.correlate2d(self.input[j], self.kernels[i, j], mode='valid')
            self.output[i] += self.biases[i]

        return self.output

    def backward(self, output_gradient, learning_rate):
        """
        output_gradient: vector columna (depth*H_out*W_out, 1) desde Flatten
        """
        # FIX: Asegurar que el reshape sea correcto
        expected_size = self.depth * self.output_height * self.output_width
        if output_gradient.size != expected_size:
            print(f"ERROR: output_gradient size {output_gradient.size} != expected {expected_size}")
            print(f"output_gradient shape: {output_gradient.shape}")
            raise ValueError("Gradient shape mismatch in Convolutional.backward()")
        
        # reshape output_gradient a 3D (depth, H_out, W_out)
        grad_3d = output_gradient.reshape(self.depth, self.output_height, self.output_width)

        kernels_gradient = np.zeros_like(self.kernels)
        input_gradient = np.zeros((self.input_depth, self.input_height, self.input_width))

        for i in range(self.depth):
            for j in range(self.input_depth):
                kernels_gradient[i, j] = signal.correlate2d(self.input[j], grad_3d[i], mode='valid')
                input_gradient[j] += signal.convolve2d(grad_3d[i], self.kernels[i, j], mode='full')

            # actualizar bias
            self.biases[i] -= learning_rate * np.sum(grad_3d[i])

        # actualizar kernels
        self.kernels -= learning_rate * kernels_gradient

        return input_gradient
