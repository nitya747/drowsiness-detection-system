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
IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 20

# Dataset Paths
# Expected structure:
# yawn_dataset/
# ├── No_Yawn/
# │   ├── img1.jpg
# │   ├── img2.jpg
# └── Yawn/
#     ├── img3.jpg
#     ├── img4.jpg
DATASET_DIR = "yawn_dataset"

def build_model():
    """Matches the architecture used in src/model/yawn_classifier.py"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        
        # 2 Output classes: No_Yawn (0), Yawn (1)
        Dense(2, activation='softmax') 
    ])
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def train_model():
    print(f"Checking for yawn dataset at: {os.path.abspath(DATASET_DIR)}")
    if not os.path.exists(DATASET_DIR):
        print(f"ERROR: Dataset folder '{DATASET_DIR}' not found.")
        print("Please create the folder with 'Yawn' and 'No_Yawn' subdirectories.")
        
        # Create a sample structure for the user
        os.makedirs(os.path.join(DATASET_DIR, "Yawn"), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, "No_Yawn"), exist_ok=True)
        print(f"I've created the folder structure for you at {DATASET_DIR}. Please add your images there.")
        return

    # Data Augmentation
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        validation_split=0.2
    )

    print("Loading Training Data...")
    train_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training"
    )

    print("Loading Validation Data...")
    val_generator = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation"
    )

    print("Class mapping:", train_generator.class_indices)

    model = build_model()
    model.summary()

    # Save the best model
    checkpoint = ModelCheckpoint(
        "models/yawn_cnn.h5", 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    
    # Early Stopping
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=7, 
        restore_best_weights=True
    )

    print("Starting Training...")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop]
    )

    print("\nTraining Complete! Model saved to models/yawn_cnn.h5")

if __name__ == "__main__":
    train_model()
