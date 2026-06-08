import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("animal_model.h5")

# Classes
classes = ['cat', 'dog']

# Window
root = tk.Tk()
root.title("Animal Recognition")

root.geometry("500x650")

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

def upload_image():

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if file_path:

        # Hiển thị ảnh
        img = Image.open(file_path)
        img = img.resize((300, 300))

        photo = ImageTk.PhotoImage(img)

        img_label.config(image=photo)
        img_label.image = photo

        # Tiền xử lý ảnh
        test_img = image.load_img(
            file_path,
            target_size=(128, 128)
        )

        img_array = image.img_to_array(test_img)

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        img_array = img_array / 255.0

        # Dự đoán
        prediction = model.predict(img_array, verbose=0)

        cat_percent = prediction[0][0] * 100
        dog_percent = prediction[0][1] * 100

        confidence = np.max(prediction) * 100

        result = classes[
            np.argmax(prediction)
        ]

        # Hiển thị kết quả
        result_label.config(
            text=f"Dự đoán: {result}\nĐộ tin cậy: {confidence:.2f}%"
        )

        # Hiển thị biểu đồ xác suất
        plt.figure(figsize=(5,3))

        plt.bar(
            ['cat', 'dog'],
            [cat_percent, dog_percent]
        )

        plt.title("Kết quả dự đoán")
        plt.ylabel("Xác suất (%)")
        plt.ylim(0, 100)

        plt.text(
            0,
            cat_percent + 2,
            f"{cat_percent:.1f}%",
            ha='center'
        )

        plt.text(
            1,
            dog_percent + 2,
            f"{dog_percent:.1f}%",
            ha='center'
        )

        plt.show()

# Button
btn = tk.Button(
    root,
    text="Chọn ảnh",
    command=upload_image,
    font=("Arial", 14)
)

btn.pack(pady=20)

root.mainloop()