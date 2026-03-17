"""
data_loader.py - Data loading and preprocessing utilities
Handles image loading, augmentation, and batch generation
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split

class DeepfakeDataLoader:
    """
    Data loader class for deepfake detection
    """
    
    def __init__(self, data_dir, img_size=(224, 224), batch_size=32):
        """
        Initialize data loader
        
        Args:
            data_dir: Path to processed_images folder
            img_size: Target image size (height, width)
            batch_size: Batch size for training
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.real_dir = os.path.join(data_dir, 'real')
        self.fake_dir = os.path.join(data_dir, 'fake')
    
    def count_images(self):
        """Count total images in dataset"""
        real_count = len([f for f in os.listdir(self.real_dir) if f.endswith('.jpg')])
        fake_count = len([f for f in os.listdir(self.fake_dir) if f.endswith('.jpg')])
        
        print(f"Real images: {real_count}")
        print(f"Fake images: {fake_count}")
        print(f"Total images: {real_count + fake_count}")
        
        return real_count, fake_count
    
    def create_data_generators(self, validation_split=0.2):
        """
        Create training and validation data generators with augmentation
        
        Args:
            validation_split: Fraction of data to use for validation
        
        Returns:
            train_generator, validation_generator
        """
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=validation_split
        )
        
        # Only rescaling for validation (no augmentation)
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split
        )
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        validation_generator = val_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        return train_generator, validation_generator
    
    def create_test_generator(self, test_dir):
        """
        Create test data generator
        
        Args:
            test_dir: Path to test images folder
        
        Returns:
            test_generator
        """
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        return test_generator
    
    def get_class_weights(self):
        """
        Calculate class weights for imbalanced datasets
        
        Returns:
            Dictionary of class weights
        """
        real_count, fake_count = self.count_images()
        total = real_count + fake_count
        
        weight_for_real = (1 / real_count) * (total / 2.0)
        weight_for_fake = (1 / fake_count) * (total / 2.0)
        
        class_weights = {0: weight_for_fake, 1: weight_for_real}
        
        print(f"\nClass weights:")
        print(f"Fake (class 0): {weight_for_fake:.3f}")
        print(f"Real (class 1): {weight_for_real:.3f}")
        
        return class_weights


def load_single_image(image_path, img_size=(224, 224)):
    """
    Load and preprocess a single image for prediction
    
    Args:
        image_path: Path to image file
        img_size: Target size
    
    Returns:
        Preprocessed image array
    """
    img = Image.open(image_path).convert('RGB')
    img = img.resize(img_size)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


# Example usage
if __name__ == "__main__":
    # Test data loader
    data_dir = r"A:\Domain Knowledge project\Project\data\processed_images"
    
    loader = DeepfakeDataLoader(data_dir)
    
    print("Counting images...")
    loader.count_images()
    
    print("\nCreating data generators...")
    train_gen, val_gen = loader.create_data_generators()
    
    print(f"\nTraining batches: {len(train_gen)}")
    print(f"Validation batches: {len(val_gen)}")
    
    print("\nClass indices:", train_gen.class_indices)
