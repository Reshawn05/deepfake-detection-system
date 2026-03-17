import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard

from model import (
    create_xception_model, 
    create_efficientnet_model, 
    create_resnet_model,
    compile_model, 
    print_model_summary
)
from data_loader import DeepfakeDataLoader

CONFIG = {
    'data_dir': r"A:\Domain Knowledge project\Project\data\preprocessed",
    'model_dir': r"A:\Domain Knowledge project\Project\models",
    'results_dir': r"A:\Domain Knowledge project\Project\results",
    'img_size': (224, 224),
    'batch_size': 32,
    'epochs': 30,
    'learning_rate': 0.0001,
    'validation_split': 0.2,
    'model_type': 'xception',   # Options: 'xception', 'efficientnet', 'resnet'
}

def setup_directories():
    os.makedirs(CONFIG['model_dir'], exist_ok=True)
    os.makedirs(CONFIG['results_dir'], exist_ok=True)
    print("Directories setup complete.")

def create_callbacks():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint = ModelCheckpoint(
        filepath=os.path.join(CONFIG['model_dir'], f'best_model_{timestamp}.keras'),  # Use Keras format for safety
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
    tensorboard = TensorBoard(
        log_dir=os.path.join(CONFIG['results_dir'], 'logs', timestamp),
        histogram_freq=1
    )
    return [checkpoint, early_stop, reduce_lr, tensorboard]

def plot_training_history(history, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(history.history['loss'], label='Train Loss')
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Precision/Recall may error if not compiled, so use try/except for plotting
    try:
        axes[1, 0].plot(history.history['precision'], label='Train Precision')
        axes[1, 0].plot(history.history['val_precision'], label='Val Precision')
    except Exception: pass
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    try:
        axes[1, 1].plot(history.history['recall'], label='Train Recall')
        axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
    except Exception: pass
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\nTraining history plot saved to: {save_path}")

def main():
    print("="*60)
    print("DEEPFAKE DETECTION MODEL TRAINING")
    print("="*60)
    setup_directories()
    # Load data
    print("\nLoading data...")
    data_loader = DeepfakeDataLoader(
        CONFIG['data_dir'],
        img_size=CONFIG['img_size'],
        batch_size=CONFIG['batch_size']
    )
    data_loader.count_images()
    train_generator, val_generator = data_loader.create_data_generators(validation_split=CONFIG['validation_split'])
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Class indices: {train_generator.class_indices}")
    class_weights = data_loader.get_class_weights()

    # Create model based on selected type
    if CONFIG['model_type'] == 'efficientnet':
        model = create_efficientnet_model(input_shape=(*CONFIG['img_size'], 3), num_classes=2)
    elif CONFIG['model_type'] == 'resnet':
        model = create_resnet_model(input_shape=(*CONFIG['img_size'], 3), num_classes=2)
    else:
        model = create_xception_model(input_shape=(*CONFIG['img_size'], 3), num_classes=2)

    model = compile_model(model, learning_rate=CONFIG['learning_rate'])
    print_model_summary(model)
    callbacks = create_callbacks()

    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    history = model.fit(
        train_generator,
        epochs=CONFIG['epochs'],
        validation_data=val_generator,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    final_model_path = os.path.join(CONFIG['model_dir'], f'final_model_{CONFIG["model_type"]}.keras')
    model.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")
    plot_path = os.path.join(CONFIG['results_dir'], f'training_history_{CONFIG["model_type"]}.png')
    plot_training_history(history, plot_path)

    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print("="*60)

if __name__ == "__main__":
    main()


