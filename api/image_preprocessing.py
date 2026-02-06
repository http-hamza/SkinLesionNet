import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array

IMG_SIZE = (224, 224)

def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = img_to_array(image)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    return image_array
