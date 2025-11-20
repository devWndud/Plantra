
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from werkzeug.utils import secure_filename
from keras.models import load_model
import numpy as np
import os
import cv2

model = load_model('model.h5')

labels = {0: 'Healthy', 1: 'Powdery', 2: 'Rust'}

def getResult(image_path):
    img = load_img(image_path, target_size=(225,225))
    x = img_to_array(img)
    x = x.astype('float32') / 255.
    x = np.expand_dims(x, axis=0)
    predictions = model.predict(x)[0]
    return predictions


fileName = '20251113_145747.jpg'

basepath = 'target'
file_path = os.path.join(
    basepath, secure_filename(f"{fileName}"))
predictions = getResult(file_path)
predicted_label = labels[np.argmax(predictions)]

print(predicted_label)
