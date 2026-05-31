import cv2
import numpy as np
from tensorflow.keras.models import load_model

class EmotionRecognizer:
    def __init__(self, model_path="models/emotion_model.h5"):

        # Load trained CNN model
        self.model = load_model(model_path)

        # Emotion labels (FER-2013)
        self.labels = [
            "Angry",
            "Disgust",
            "Fear",
            "Happy",
            "Sad",
            "Surprise",
            "Neutral"
        ]

    def preprocess(self, face_img):

        # Convert to grayscale
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

        # Resize to model input size
        gray = cv2.resize(gray, (48, 48))

        # Normalize
        gray = gray / 255.0

        # Reshape for CNN: (1,48,48,1)
        gray = np.reshape(gray, (1, 48, 48, 1))

        return gray

    def predict(self, face_img):

        processed = self.preprocess(face_img)

        preds = self.model.predict(processed, verbose=0)

        emotion_index = np.argmax(preds)
        emotion = self.labels[emotion_index]

        confidence = float(np.max(preds))

        return emotion, confidence