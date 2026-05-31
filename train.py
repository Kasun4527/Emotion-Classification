import numpy as np
import os
import cv2
import requests
import zipfile
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import kagglehub

# ---------------- Download Dataset to Local Folder ----------------
DATASET_DIR = "./fer2013_dataset"

if not os.path.exists(DATASET_DIR):
    print("Downloading dataset...")
    cache_path = kagglehub.dataset_download("msambare/fer2013")
    print(f"Cached at: {cache_path}")

    # Copy from cache to local project folder
    import shutil
    shutil.copytree(cache_path, DATASET_DIR)
    print(f"Dataset copied to: {DATASET_DIR}")
else:
    print(f"Dataset already exists at: {DATASET_DIR}")

# ---------------- Emotion Classes ----------------
emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ---------------- Load Images ----------------
X, y = [], []

for split in ['train', 'test']:
    split_path = os.path.join(DATASET_DIR, split)
    if not os.path.exists(split_path):
        print(f"Skipping missing split: {split_path}")
        continue
    for label, emotion in enumerate(emotions):
        emotion_path = os.path.join(split_path, emotion)
        if not os.path.exists(emotion_path):
            print(f"Skipping missing emotion folder: {emotion_path}")
            continue
        files = os.listdir(emotion_path)
        print(f"Loading {len(files)} images from {split}/{emotion}")
        for img_file in files:
            img_path = os.path.join(emotion_path, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (48, 48))
            X.append(img.reshape(48, 48, 1))
            y.append(label)

X = np.array(X, dtype=np.float32) / 255.0
y = np.array(y)
print(f"\nTotal samples: {len(X)}, Classes: {np.unique(y)}")

# ---------------- Train/Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ---------------- CNN Model ----------------
model = Sequential()
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)))
model.add(MaxPooling2D(2,2))
model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(7, activation='softmax'))

# ---------------- Compile ----------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ---------------- Train ----------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=25,
    batch_size=64
)

# ---------------- Save Model ----------------
os.makedirs("models", exist_ok=True)
model.save("models/emotion_model.h5")
print("✅ Model training complete and saved!")
EOF