import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
def verificar_img(img):
    model = load_model("keras_model.h5", compile=False)
    with open("labels.txt", "r") as f:
        class_names = f.readlines()
    image = Image.open(img).convert("RGB")
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    image_array = (np.asarray(image).astype(np.float32) / 127.5) - 1
    data = np.expand_dims(image_array, axis=0)
    prediction = model.predict(data)
    index = np.argmax(prediction)
    confidence = prediction[0][index]
    class_name = class_names[index][2:].strip()

    return (class_name, confidence*100)
