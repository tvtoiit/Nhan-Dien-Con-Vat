from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Chuẩn hóa dữ liệu
# 20% dữ liệu → Validation
# 80% dữ liệu → Training
# Train images: 5122
# Validation images: 1280
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Load dữ liệu train
train_data = train_datagen.flow_from_directory(
    'dataset',
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# Load validation
val_data = train_datagen.flow_from_directory(
    'dataset',
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("Train images:", train_data.samples)
print("Validation images:", val_data.samples)

print("Classes:")
print(train_data.class_indices)

# Tạo model CNN
model = Sequential()

model.add(
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(128,128,3)
    )
)

model.add(MaxPooling2D(2,2))

model.add(
    Conv2D(
        64,
        (3,3),
        activation='relu'
    )
)

model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(
    Dense(
        128,
        activation='relu'
    )
)

# 2 class: cat, dog
model.add(
    Dense(
        2,
        activation='softmax'
    )
)

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
history = model.fit(
    train_data,
    epochs=10,
    validation_data=val_data
)

# ==========================
# Accuracy Graph
# ==========================
plt.figure(figsize=(8,5))

plt.plot(
    history.history['accuracy'],
    label='Train Acc'
)

plt.plot(
    history.history['val_accuracy'],
    label='Val Acc'
)

plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.legend()
plt.grid(True)

plt.savefig('accuracy.png')
plt.show()

# ==========================
# Loss Graph
# ==========================
plt.figure(figsize=(8,5))

plt.plot(
    history.history['loss'],
    label='Train Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.legend()
plt.grid(True)

plt.savefig('loss.png')
plt.show()

# ==========================
# Confusion Matrix
# ==========================
val_data.reset()

predictions = model.predict(val_data)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = val_data.classes

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(6,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['cat', 'dog'],
    yticklabels=['cat', 'dog']
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

plt.savefig('confusion_matrix.png')
plt.show()

# ==========================
# Precision - Recall - F1
# ==========================
report = classification_report(
    y_true,
    y_pred,
    target_names=['cat', 'dog']
)

print("\nClassification Report:\n")
print(report)

with open(
    "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# Save model
model.save("animal_model.h5")

print("Train thành công!")
