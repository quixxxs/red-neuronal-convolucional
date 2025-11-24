import numpy as np
import pickle
from network import predict
from load_img import load_image  # tu función de carga de imagen

# Ruta del modelo entrenado
model_path = 'trained_model.pkl'
# Ruta de la imagen a predecir
img_path = 'C:\\Users\\erick.escoto\\Desktop\\Proyectos\\my_utcd\\red convolucional\\red-neuronal-convolucional\\paquito.jpg'

# -----------------------------
# Cargar modelo entrenado
# -----------------------------
with open(model_path, 'rb') as f:
    network = pickle.load(f)

# -----------------------------
# Cargar imagen
# -----------------------------
img = load_image(img_path, target_size=(64,64))

# -----------------------------
# Ajustar shape para la red
# -----------------------------
if img.ndim == 1:
    side = int(np.sqrt(img.size))
    if side * side != img.size:
        raise ValueError(f"No se puede reconstruir la imagen cuadrada: {img.size}")
    img = img.reshape(side, side)

if img.ndim == 2:  # grayscale
    img = np.stack([img]*3, axis=0)  # (C,H,W)
elif img.ndim == 3:
    if img.shape[2] == 3:  # RGB
        img = img.transpose(2,0,1)  # (C,H,W)
    elif img.shape[2] == 1:  # grayscale con canal
        img = img.transpose(2,0,1)
    else:
        raise ValueError(f"Unexpected number of channels: {img.shape[2]}")
else:
    raise ValueError(f"Unexpected image shape: {img.shape}")

# Normalizar pixeles a [0,1]
img = img / 255.0

# -----------------------------
# Predecir con la red
# -----------------------------
output = predict(network, img)

# -----------------------------
# Interpretar resultados
# -----------------------------
# Suponiendo que la clase 'carros' es la segunda, index=1
class_names = ['bikes', 'carros', 'gatos', 'pizzas', 'rosas']

pred_index = np.argmax(output)
pred_class = class_names[pred_index]
pred_prob = output[pred_index][0]  # shape (1,)

print(f"Clase predicha: {pred_class}")
print(f"Probabilidad: {pred_prob:.4f}")

if pred_class == 'carros':
    print("Es un carro")
else:
    print("No es un carro")
