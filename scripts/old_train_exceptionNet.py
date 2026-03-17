import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import os

# === Set Directory Paths ===
train_dir = r"A:\Domain Knowledge project\Project\data\split_images\train"
val_dir = r"A:\Domain Knowledge project\Project\data\split_images\val"
test_dir = r"A:\Domain Knowledge project\Project\data\split_images\test"  # For later evaluation

# === Data Generators with Augmentation for Train ===
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)
val_gen = ImageDataGenerator(rescale=1./255)

img_size = (224, 224)
batch_size = 32

train_data = train_gen.flow_from_directory(
    train_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical"
)
val_data = val_gen.flow_from_directory(
    val_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical"
)



import numpy as np

# Print the mapping for classes
print("Class indices:", train_data.class_indices)

# Count how many samples belong to each class
unique, counts = np.unique(train_data.classes, return_counts=True)
print("Samples per class:", dict(zip(unique, counts)))






#XceptionNet Model 
base_model = Xception(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False  

for layer in base_model.layers[-40:]:
    layer.trainable = True    

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(2, activation='softmax')(x)  

model = Model(inputs=base_model.input, outputs=output)

# === Compile with Lower Learning Rate for Fine-Tuning ===
model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

# === Check Model Summary ===
print(model.summary())

# Model Training 
history = model.fit(
    train_data,
    epochs=30,
    validation_data=val_data,
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint('models/best_xception.h5', save_best_only=True, monitor='val_accuracy'),
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
    ]
)

# Save Final Model 
model.save(r'A:\Domain Knowledge project\Project\models\final_xception.h5')
print("Training complete! Best model saved as A:\\Domain Knowledge project\\Project\\models\\best_xception.h5")
