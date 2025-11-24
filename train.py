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
    # 1️⃣ Cargar datos de entrenamiento (RGB, 128x128)
    X, y = load_dataset(
        'C:\\Users\\erick.escoto\\Desktop\\Proyectos\\my_utcd\\red convolucional\\red-neuronal-convolucional\\train',
        target_size=(128,128)
    )
    
    # X ya tiene shape (num_images, 3, 128, 128)
    print("Shape de X:", X.shape, "Shape de y:", y.shape)
    
    # 2️⃣ Tomar la primera imagen para calcular input_size dinámicamente
    test_x = X[0]  # shape: (3,128,128)
    
    conv = Convolutional(input_shape=(3,128,128), kernel_size=5, depth=8)
    test_x = conv.forward(test_x)
    test_x = Tanh().forward(test_x)
    test_x = MaxPooling().forward(test_x)
    flat = Flatten()
    flat_output = flat.forward(test_x)
    
    input_size = flat_output.shape[0]
    print("Shape de salida de Flatten:", flat_output.shape, "→ Input size para Dense:", input_size)
    
    # 3️⃣ Crear la red neuronal
    num_classes = len(np.unique(y))  # automáticamente detecta 5 clases
    network = [
        Convolutional(input_shape=(3,128,128), kernel_size=5, depth=8),
        Tanh(),
        MaxPooling(),
        Flatten(),
        Dense(input_size, 128),
        Tanh(),
        Dense(128, num_classes),
        Softmax(),  # para salida de varias clases
    ]
    
    # 4️⃣ Entrenar la red
    train(network, mse, mse_prime, X, y, epochs=5, learning_rate=0.01)
    
    # 5️⃣ Guardar modelo entrenado
    with open('trained_model.pkl', 'wb') as f:
        pickle.dump(network, f)

if __name__ == "__main__":
    main()
