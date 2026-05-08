import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# Load trained model
model = load_model("fruit_model.h5")

# Class names
classes = ['apple', 'banana', 'carrot', 'tomato']

# Calories dictionary
calories = {
    'apple': 52,
    'banana': 89,
    'carrot': 41,
    'tomato': 18
}

# Image path
img_path = "sample.jpg"

# Load image
img = image.load_img(img_path, target_size=(224,224))

img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prediction
prediction = model.predict(img_array)

predicted_class = classes[np.argmax(prediction)]

confidence = np.max(prediction) * 100

# Output
print("\nDetected Item:", predicted_class)
print("Estimated Calories:", calories[predicted_class], "kcal")
print("Confidence:", round(confidence,2), "%")