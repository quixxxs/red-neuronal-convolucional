import numpy as np
from layer import Layer

class MaxPooling(Layer):
    def __init__(self, size=2, stride=2):
        self.size = size
        self.stride = stride

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"MaxPooling recibió array con shape {x.shape}, se esperaba 3D")
    
        # asegurar que x tenga 3 dimensiones (C, H, W)
        if x.ndim == 2:  # solo H, W
            x = x[np.newaxis, :, :]
        self.input = x

        C, H, W = x.shape
        out_H = (H - self.size) // self.stride + 1
        out_W = (W - self.size) // self.stride + 1

        out = np.zeros((C, out_H, out_W))
        self.max_indices = np.zeros_like(out, dtype=tuple)  # guardar índice del máximo para backward

        for c in range(C):
            for i in range(out_H):
                for j in range(out_W):
                    h_start = i * self.stride
                    w_start = j * self.stride
                    window = x[c, h_start:h_start+self.size, w_start:w_start+self.size]
                    max_val = np.max(window)
                    out[c, i, j] = max_val
                    # guardar la posición del máximo dentro de la ventana
                    max_pos = np.unravel_index(np.argmax(window), window.shape)
                    self.max_indices[c, i, j] = (h_start + max_pos[0], w_start + max_pos[1])
        return out

    def backward(self, output_gradient, learning_rate):
        """
        output_gradient: gradiente que llega de la siguiente capa (C, H_out, W_out)
        learning_rate: no se usa en maxpooling
        """
        C, H, W = self.input.shape
        dx = np.zeros_like(self.input)

        out_H, out_W = output_gradient.shape[1], output_gradient.shape[2]

        for c in range(C):
            for i in range(out_H):
                for j in range(out_W):
                    h_idx, w_idx = self.max_indices[c, i, j]
                    dx[c, h_idx, w_idx] = output_gradient[c, i, j]
        return dx
