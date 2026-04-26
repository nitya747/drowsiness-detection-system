import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Ensure models directory exists
if not os.path.exists("models"):
    os.makedirs("models")

# Hyperparameters
IMG_SIZE = 24
BATCH_SIZE = 32
EPOCHS = 15

# Dataset Paths (You must create these folders and place your images inside!)
# Expected structure:
# dataset/
# ├── Open_Eyes/
# │   ├── img1.jpg
# │   ├── img2.jpg
# └── Closed_Eyes/
#     ├── img3.jpg
#     ├── img4.jpg
DATASET_DIR = "dataset"

def build_model():
    """Matches the exact architecture used in src/model/eye_classifier.py"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        
        # 2 Output classes: Closed (0), Open (1)
        Dense(2, activation='softmax') 
    ])
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def train_model():
    print(f"Checking for dataset at: {os.path.abspath(DATASET_DIR)}")
    if not os.path.exists(DATASET_DIR):
        print("ERROR: Dataset folder not found. Please create the 'dataset' folder with 'Open_Eyes' and 'Closed_Eyes' subdirectories.")
        return

    # Data Augmentation (Helps model generalize better by slightly altering images)
    datagen = ImageDataGenerator(
        rescale=1./255,          # Normalize pixel values
        rotation_range=10,       # Slight tilts
        zoom_range=0.1,          # Slight zooms
        width_shift_range=0.1,   # Horizontal shifts
        height_shift_range=0.1,  # Vertical shifts
        validation_split=0.2     # Use 20% of images for testing/validation
    )

    print("Loading Training Data...")
    train_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",   # Model expects 1-channel images
        class_mode="categorical",
        subset="training"
    )

    print("Loading Validation Data...")
    val_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        class_mode="categorical",
        subset="validation"
    )

    # Class mappings ensure Open/Closed match our main.py logic
    print("Class mapping:", train_generator.class_indices)

    model = build_model()
    model.summary()

    # Save the best model during training
    checkpoint = ModelCheckpoint(
        "models/eye_cnn.h5", 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    
    # Stop early if the model stops improving
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True
    )

    print("Starting Training...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop]
    )

    print("\n" + "="*40)
    print("TRAINING COMPLETE!")
    print(f"Model saved to: models/eye_cnn.h5")
    print(f"Final Validation Accuracy: {max(history.history['val_accuracy']):.4f}")
    print("="*40)
    print("The system will now use this CNN model in main.py.")
    print("If results are still poor, collect more balanced data using collect_data.py.")

if __name__ == "__main__":
    train_model()
