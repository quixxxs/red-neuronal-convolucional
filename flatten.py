from layer import Layer

class Flatten(Layer):
    def forward(self, input):
        self.input_shape = input.shape
        #print(input.flatten().reshape(-1,1))
        if input.size == 0:
            raise ValueError("Flatten recibió un array vacío")
        return input.reshape(-1,1)

    def backward(self, output_gradient, learning_rate):
        #print(output_gradient.reshape(self.input_shape))
        return output_gradient.reshape(self.input_shape)
