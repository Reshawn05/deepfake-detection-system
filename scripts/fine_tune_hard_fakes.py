import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import os

# Load your best existing model
best_model_path = r"A:\Domain Knowledge project\Project\models\best_xception.h5"
model = tf.keras.models.load_model(best_model_path)

img_size = (224, 224)
batch_size = 8

# Normal train data (use TRAIN, not test)
train_dir = r"A:\Domain Knowledge project\Project\data\split_images\train"
train_gen = ImageDataGenerator(rescale=1./255)
train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=True
)

# Hard fake data (parent folder, contains subfolder 'fake')
hard_fake_dir = r"A:\Domain Knowledge project\Project\data\hard_samples"
hard_gen = ImageDataGenerator(rescale=1./255)
hard_data = hard_gen.flow_from_directory(
    hard_fake_dir,              # expects subfolder 'fake'
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=True
)

# Very low learning rate for fine‑tuning
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Train a few epochs, alternating normal + hard data
for epoch in range(3):   # try 3–5 epochs
    print(f"\nEpoch {epoch+1} on normal train data")
    model.fit(train_data, epochs=1, verbose=1)

    print(f"\nEpoch {epoch+1} on hard fake data")
    model.fit(hard_data, epochs=1, verbose=1)

# Save new fine‑tuned model
fine_tuned_path = r"A:\Domain Knowledge project\Project\models\fine_tuned_xception_hard_fakes.h5"
model.save(fine_tuned_path)
print("Fine‑tuned model saved to:", fine_tuned_path)
