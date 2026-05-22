from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Chuẩn hóa dữ liệu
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
    subset='validation'
)

# Tạo model CNN
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

# 4 class
model.add(Dense(2, activation='softmax'))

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

# Save model
model.save("animal_model.h5")

print("Train thành công!")


import matplotlib.pyplot as plt

# Accuracy
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()