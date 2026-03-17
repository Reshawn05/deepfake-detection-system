import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os

# ==== Optional: log which device (CPU/GPU) each op uses ====
# tf.debugging.set_log_device_placement(True)

# ==== Simple GPU check ====
print("=" * 60)
print("GPU CHECK FROM XCEPTION TRAINING SCRIPT")
print("Available devices:", tf.config.list_physical_devices())
print("GPUs:", tf.config.list_physical_devices('GPU'))
print("=" * 60)

# === Set Directory Paths ===
train_dir = r"A:\College\Domain Knowledge project\Project\data\split_images\train"
val_dir   = r"A:\College\Domain Knowledge project\Project\data\split_images\val"
test_dir  = r"A:\College\Domain Knowledge project\Project\data\split_images\test"  # For later eval

#Augmentation 
train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.25,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
)

val_gen = ImageDataGenerator(rescale=1.0 / 255)

img_size   = (224, 224)
batch_size = 8  

train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
)

val_data = val_gen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
)

# === Class Weights (to help with imbalance) ===
# fake = class 0, real = class 1 (adjust if your mapping differs)
class_weight = {0: 1.2, 1: 0.9}

# === XceptionNet Model with Deeper Fine-Tuning ===
base_model = Xception(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3),
)

# First freeze everything
base_model.trainable = False

# Then unfreeze more of the top layers for fine-tuning (e.g., last 80)
for layer in base_model.layers[-80:]:
    layer.trainable = True

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(2, activation="softmax")(x)  # 2 classes: real/fake

model = Model(inputs=base_model.input, outputs=output)

# === Compile with lower LR and more metrics ===
initial_lr = 5e-5  # slightly lower than before

model.compile(
    optimizer=Adam(learning_rate=initial_lr),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# === Callbacks: checkpoint, early stopping, LR scheduler ===
models_dir = r"A:\College\Domain Knowledge project\Project\models"
os.makedirs(models_dir, exist_ok=True)

checkpoint_cb = ModelCheckpoint(
    filepath=os.path.join(models_dir, "best_xception.h5"),
    save_best_only=True,
    monitor="val_accuracy",
    mode="max",
    verbose=1,
)

earlystop_cb = EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    restore_best_weights=True,
    verbose=1,
)

reducelr_cb = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1,
)

callbacks = [checkpoint_cb, earlystop_cb, reducelr_cb]

# === Model Training ===
history = model.fit(
    train_data,
    epochs=40,  # let early stopping decide when to stop
    validation_data=val_data,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1,
)

# === Save Final Model ===
final_path = os.path.join(models_dir, "final_xception.h5")
model.save(final_path)
print("Training complete!")
print("Best model saved as:", os.path.join(models_dir, "best_xception.h5"))
print("Final model saved as:", final_path)
