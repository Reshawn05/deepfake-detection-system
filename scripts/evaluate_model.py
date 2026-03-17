import numpy as np
import os
import shutil
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# Load best saved model
model = tf.keras.models.load_model(
    r"A:\Domain Knowledge project\Project\models\fine_tuned_xception_hard_fakes.h5",
    compile=False
)


model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Set test directory path
test_dir = r"A:\Domain Knowledge project\Project\data\split_images\test"
img_size = (224, 224)
batch_size = 32

test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

results = model.evaluate(test_gen)
print(f"Test loss: {results[0]:.4f}")
print(f"Test accuracy: {results[1]*100:.2f}%")

# Get predictions
y_pred = model.predict(test_gen)
y_pred_labels = np.argmax(y_pred, axis=1)
y_true = test_gen.classes

# class index for 'fake' from your generator
print("Class indices:", test_gen.class_indices)
fake_index = test_gen.class_indices['fake']

# Find hard fake indices: true=fake, predicted!=fake
hard_fake_idxs = np.where((y_true == fake_index) & (y_pred_labels != fake_index))[0]
print("Number of hard fake samples:", len(hard_fake_idxs))

# Folder to store hard fake images
hard_fake_dir = r"A:\Domain Knowledge project\Project\data\hard_samples\fake"
os.makedirs(hard_fake_dir, exist_ok=True)

# Copy those images
for i in hard_fake_idxs:
    src_rel_path = test_gen.filenames[i]          # e.g. 'fake/img123.jpg'
    src_full_path = os.path.join(test_gen.directory, src_rel_path)
    dst_full_path = os.path.join(hard_fake_dir, os.path.basename(src_rel_path))
    shutil.copy2(src_full_path, dst_full_path)

print("Copied hard fake images to:", hard_fake_dir)

# Print confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred_labels))

# Print classification report (precision, recall, F1-score)
target_names = list(test_gen.class_indices.keys())
print("Classification Report:")
print(classification_report(y_true, y_pred_labels, target_names=target_names))
