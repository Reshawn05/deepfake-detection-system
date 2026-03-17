import  tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalize
x_train, x_test = x_train/255.0, x_test/255.0

# Create tf.data datasets and resize on the fly
BATCH_SIZE = 16
IMG_SIZE = (224, 224)
train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_ds = train_ds.map(lambda x, y: (tf.image.resize(x, IMG_SIZE), y))
train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
test_ds = test_ds.map(lambda x, y: (tf.image.resize(x, IMG_SIZE), y))
test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# Load the pretrained mobileNetV2
base_model = tf.keras.applications.MobileNetV2(input_shape = (224, 224, 3), include_top = False, weights = 'imagenet')
base_model.trainable = False
# Add Classification head
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(10, activation = 'softmax')
])

# Compile of train
model.compile(optimizer = 'adam', loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])
history = model.fit(train_ds, epochs = 5, validation_data = test_ds)

# Plot Accuracy
plt.plot(history.history['accuracy'], label = 'Train accuracy')
plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Transfer Learning on CIFAR-10 (Efficient)')
plt.show()
