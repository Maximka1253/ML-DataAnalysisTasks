from PIL import Image
import tensorflow as tf
import numpy as np

def checkmask(image_path, model_path="vgg19_masks_classification.keras"):
    model = tf.keras.models.load_model(model_path)
    # Получаем размер входного слоя нейросети и преобразуем изображение к нему
    height, width = model.input_shape[1:3]

    image = Image.open(image_path).convert("RGB")
    image = image.resize((width, height))

    x = np.array(image)
    x = np.expand_dims(x, axis=0)

    result = model.predict(x)

    prob = result[0][0]
    return "В маске" if prob >= 0.5 else "Без маски"