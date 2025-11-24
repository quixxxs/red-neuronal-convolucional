from activations import Tanh, Sigmoid, Softmax
from dense import Dense
from convolutional import Convolutional
from flatten import Flatten
from maxpool import MaxPooling
from mse import mse, mse_prime
from network import train
from load_img import load_dataset
import pickle
import numpy as np

def main():
    # cargar datos de entrenamiento
    X, y = load_dataset('C:\\Users\\Quixs\\OneDrive\\Desktop\\2025\\cnn\\train', target_size=(700, 600))
    
    # convertir X a 3D para la capa convolucional (samples, channels, height, width)
    X_conv = np.array([x.reshape(1, 700, 600) for x in X])

    test_x = X_conv[0]  # tomar la primera imagen
    conv = Convolutional(input_shape=(1,700,600), kernel_size=5, depth=8)
    test_x = conv.forward(test_x)
    test_x = Tanh().forward(test_x)
    test_x = MaxPooling().forward(test_x)
    flat = Flatten()
    flat_output = flat.forward(test_x)
    print("Shape de salida de Flatten:", flat_output.shape)
    input_size = flat_output.shape[0]  # tamaño exacto para Dense

    # crear la red neuronal
    network = [
        Convolutional(input_shape=(1,700,600), kernel_size=5, depth=8),
        Tanh(),
        MaxPooling(),
        Flatten(),
        Dense(input_size, 128),
        Tanh(),
        Dense(128, 1),
        Sigmoid(),
    ]

    train(network, mse, mse_prime, X_conv, y, epochs=5, learning_rate=0.01)

    # guardar el modelo entrenado
    with open('trained_model.pkl', 'wb') as f:
        pickle.dump(network, f)

if __name__ == "__main__":
    main()