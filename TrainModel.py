from network import Dense, Tanh, Softmax, Flatten, train, cross_entropy, cross_entropy_prime
from convolutional import Convolutional
from maxpool import MaxPooling
from LoadData import load_dataset
import pickle
import numpy as np

def main():
    # 1️⃣ Cargar datos
    X, y = load_dataset(
        'C:\\Users\\erick.escoto\\Desktop\\Proyectos\\my_utcd\\red convolucional\\red-neuronal-convolucional\\train',
        target_size=(64,64)
    )
    print("Shape X:", X.shape, "Shape y:", y.shape)

    # 2️⃣ One-hot encoding
    num_classes = len(np.unique(y))
    y_one_hot = np.zeros((len(y), num_classes, 1))
    for i, label in enumerate(y):
        y_one_hot[i, int(label), 0] = 1
    print("DEBUG - Primer y_one_hot sample:", y_one_hot[0].flatten())



    # 3️⃣ Calcular input size dinámico
    test_x = X[0]
    conv = Convolutional(input_shape=(3,64,64), kernel_size=3, depth=16)
    test_x = conv.forward(test_x)
    test_x = Tanh().forward(test_x)
    test_x = MaxPooling().forward(test_x)
    flat = Flatten()
    flat_output = flat.forward(test_x)
    input_size = flat_output.shape[0]
    print("Input size para Dense:", input_size)

    # 4️⃣ Crear la red
    network = [
        Convolutional(input_shape=(3,64,64), kernel_size=3, depth=16),
        Tanh(),
        MaxPooling(),
        Flatten(),
        Dense(input_size, 128),
        Tanh(),
        Dense(128, num_classes),
        Softmax()
    ]

    # 5️⃣ Entrenar
        # 5️⃣ Entrenar
    train(network, cross_entropy, cross_entropy_prime, X, y_one_hot, epochs=50, learning_rate=0.01)

    # 6️⃣ Guardar modelo
    with open('trained_model.pkl', 'wb') as f:
        pickle.dump(network, f)

if __name__ == "__main__":
    main()
