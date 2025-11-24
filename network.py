def predict(network, x):
    output = x.reshape(1,700,600)  # input 3D
    for layer in network:
        output = layer.forward(output)    
        #print(f"{layer.__class__.__name__} output shape: {output.shape}")    
    return output

def train(network, loss, loss_prime, x_train, y_train, epochs = 1000, learning_rate = 0.01, verbose = True):
    for e in range(epochs):
        error = 0
        # por cada par x,y del dataset, primero se ejecuta el forward propagation
        # luego se calcula el error y finalmente se ejecuta el backward propagation
        # el output de una capa es el input de la siguiente
        for x, y in zip(x_train, y_train):
            # forward
            output = predict(network, x)

            # error
            error += loss(y, output)

            # backward
            # calculamos la derivada del error con respecto a y (el output)
            # iteramos sobre las capas en orden inverso y pasamos la derivada
            # como paramétro de la función backward de cada capa
            grad = loss_prime(y, output)
            for layer in reversed(network):
                grad = layer.backward(grad, learning_rate)

        error /= len(x_train)
        if verbose:
            print(f"{e + 1}/{epochs}, error={error}")