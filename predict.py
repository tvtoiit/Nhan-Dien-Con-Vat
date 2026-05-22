import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("animal_model.h5")

# Tên class
classes = ['cat', 'dog']

# Load ảnh test
img = image.load_img(
    'test/test.jpeg',
    target_size=(128,128)
)

# Convert ảnh
img_array = image.img_to_array(img)

# Thêm chiều dữ liệu
img_array = np.expand_dims(img_array, axis=0)

# Chuẩn hóa
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)

# Độ chính xác
confidence = np.max(prediction) * 100

# Kết quả
result = classes[np.argmax(prediction)]

print("Con vật là:", result)
print("Độ chính xác:", round(confidence, 2), "%")

# Kết quả
result = classes[np.argmax(prediction)]

print("Con vật là:", result)