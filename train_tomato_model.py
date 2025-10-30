from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# --- 1. Data Generators ---

# Training data with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2  # 20% for validation
)

# Validation data: only rescale
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# --- 2. Flow from directory ---
train_generator = train_datagen.flow_from_directory(
    'tomato_dataset/',        # Your dataset folder
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_generator = val_datagen.flow_from_directory(
    'tomato_dataset/',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# Print class indices for mapping
print("Class indices:", train_generator.class_indices)

# --- 3. Build CNN model ---
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),  # prevents overfitting
    Dense(train_generator.num_classes, activation='softmax')
])

# --- 4. Compile model ---
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- 5. Train model ---
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=25,          # increased epochs for better learning
    verbose=1
)

# --- 6. Save trained model ---
model.save('tomato_disease_model.h5')
print("✅ Tomato disease model trained and saved as tomato_disease_model.h5")
