import numpy as np
from PIL import Image
import os

def load_image(path, target_size=(700, 600)):
    img = Image.open(path).convert('L').resize(target_size)
    return np.array(img).flatten() / 255.0  

def load_dataset(directory, target_size=(700, 600)):
    X = []
    y = []
    
    for label_name in ["carros", "no_carros"]:
        label_dir = os.path.join(directory, label_name)
        if not os.path.isdir(label_dir):
            continue

        label = 1 if label_name == "carros" else 0

        for fname in os.listdir(label_dir):
            fpath = os.path.join(label_dir, fname)

            try:
                img = Image.open(fpath).convert("L")  
                img = img.resize(target_size)
                arr = np.array(img, dtype=np.float32) / 255.0
                arr = arr.reshape(1, target_size[0], target_size[1])
                X.append(arr)
                y.append(label)

            except Exception as e:
                print("Error cargando imagen", fpath, "->", e)
            
    X = np.array(X)                   
    y = np.array(y, dtype=np.float32).reshape(-1,1)  
    print("Loaded", len(X), "images. caros:", int(y.sum()), "not-carros:", len(y)-int(y.sum()))
    return X, y