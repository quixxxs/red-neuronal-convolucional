import numpy as np
from PIL import Image
import os


def load_image(path, target_size=(64, 64)):
    img = Image.open(path).convert('L').resize(target_size)
    return np.array(img).flatten() / 255.0  

def load_dataset(directory, target_size=(64, 64)):
    X = []
    y = []
    
    # Detectar automáticamente todas las clases (subcarpetas)
    class_names = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
    class_names.sort()  # para tener etiquetas consistentes
    print("Clases detectadas:", class_names)
    
    for idx, label_name in enumerate(class_names):
        label_dir = os.path.join(directory, label_name)
        for fname in os.listdir(label_dir):
            fpath = os.path.join(label_dir, fname)
            try:
                img = Image.open(fpath).convert("RGB")  # Mantener RGB
                img = img.resize(target_size)
                arr = np.array(img, dtype=np.float32) / 255.0
                # Convertir a (channels, height, width) para CNN
                arr = np.transpose(arr, (2, 0, 1))  
                X.append(arr)
                y.append(idx)
            except Exception as e:
                print("Error cargando imagen", fpath, "->", e)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32).reshape(-1, 1)
    
    # Imprimir resumen de cantidad de imágenes por clase
    counts = {name: sum(y.flatten() == i) for i, name in enumerate(class_names)}
    print("Loaded", len(X), "images.", counts)
    
    return X, y
