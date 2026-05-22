import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("animal_model.h5")

# Class
classes = ['cat', 'dog']

# Window
root = tk.Tk()
root.title("Animal Recognition")

root.geometry("500x600")

# Label image
img_label = tk.Label(root)
img_label.pack(pady=20)

# Result
result_label = tk.Label(
    root,
    text="Kết quả sẽ hiển thị ở đây",
    font=("Arial", 16)
)

result_label.pack(pady=20)

# Function upload
def upload_image():

    file_path = filedialog.askopenfilename()

    if file_path:

        # Show image
        img = Image.open(file_path)
        img = img.resize((300,300))

        photo = ImageTk.PhotoImage(img)

        img_label.config(image=photo)
        img_label.image = photo

        # Predict
        test_img = image.load_img(
            file_path,
            target_size=(128,128)
        )

        img_array = image.img_to_array(test_img)

        img_array = np.expand_dims(img_array, axis=0)

        img_array = img_array / 255.0

        prediction = model.predict(img_array)

        confidence = np.max(prediction) * 100

        result = classes[np.argmax(prediction)]

        # Nếu độ chính xác thấp
        if confidence < 60:

            result_label.config(
                text="Ảnh không phải mèo hoặc chó"
            )

        else:

            result_label.config(
                text=f"Con vật: {result}\nĐộ chính xác: {confidence:.2f}%"
            )

# Button
btn = tk.Button(
    root,
    text="Chọn ảnh",
    command=upload_image,
    font=("Arial", 14)
)

btn.pack(pady=20)

# Run
root.mainloop()