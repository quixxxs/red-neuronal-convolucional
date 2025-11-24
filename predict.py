from network import predict
from load_img import load_image
import pickle

# cargar modelo entrenado
with open('trained_model.pkl', 'rb') as f:
    network = pickle.load(f)

# cargar imagen
img_path = 'C:\\Users\\Quixs\\OneDrive\\Desktop\\2025\\cnn\\1Pete.png'
img = load_image(img_path, target_size=(700, 600))
img_conv = img.reshape(1, 700, 600)  # reshape para la capa convolucional

# predecir
output = predict(network, img_conv)

if output[0][0] > 0.5:
    print("Es un carro")
else:
    print("No es un carro")

print("probabilidad de ser un carro:", output[0][0])