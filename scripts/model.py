"""
model.py - Deep Learning Model Architecture for Deepfake Detection
Uses XceptionNet with transfer learning for binary classification
"""

import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam

def create_xception_model(input_shape=(224, 224, 3), num_classes=2):
    """
    Create XceptionNet model with transfer learning
    
    Args:
        input_shape: Input image dimensions (height, width, channels)
        num_classes: Number of output classes (2 for real/fake)
    
    Returns:
        Compiled Keras model
    """
    # Load pre-trained XceptionNet (without top classification layer)
    base_model = Xception(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Add custom classification layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create final model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model


def create_efficientnet_model(input_shape=(224, 224, 3), num_classes=2):
    """
    Alternative: EfficientNet model (lighter and faster)
    
    Args:
        input_shape: Input image dimensions
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    from tensorflow.keras.applications import EfficientNetB0
    
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model


def compile_model(model, learning_rate=0.0001):
    """
    Compile model with optimizer, loss, and metrics
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for optimizer
    
    Returns:
        Compiled model
    """
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.Precision(),
                 tf.keras.metrics.Recall(),
                 tf.keras.metrics.AUC()]
    )
    
    return model


def unfreeze_model(model, num_layers_to_unfreeze=20):
    """
    Unfreeze top layers of base model for fine-tuning
    
    Args:
        model: Compiled model
        num_layers_to_unfreeze: Number of top layers to unfreeze
    
    Returns:
        Model with unfrozen layers
    """
    # Get base model
    base_model = model.layers[0]
    
    # Unfreeze top layers
    for layer in base_model.layers[-num_layers_to_unfreeze:]:
        layer.trainable = True
    
    return model


def print_model_summary(model):
    """
    Print detailed model architecture
    """
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE SUMMARY")
    print("="*60)
    model.summary()
    print("="*60)
    
    # Count trainable parameters
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable_params = sum([tf.size(w).numpy() for w in model.non_trainable_weights])
    
    print(f"\nTrainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    print(f"Total parameters: {trainable_params + non_trainable_params:,}")
    print("="*60 + "\n")


# Example usage
if __name__ == "__main__":
    print("Creating Deepfake Detection Model...")
    
    # Create model
    model = create_xception_model()
    
    # Compile model
    model = compile_model(model)
    
    # Print summary
    print_model_summary(model)
    
    print("Model created successfully!")
    print("\nModel type: XceptionNet with Transfer Learning")
    print("Input shape: (224, 224, 3)")
    print("Output: 2 classes (Real/Fake)")


def create_resnet_model(input_shape=(224, 224, 3), num_classes=2):
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)
    return model
