import cv2
import numpy as np
import os

MODEL_DETECTOR = "models/face_detection_yunet_2023mar.onnx"
MODEL_RECOGNIZER = "models/face_recognition_sface_2021dec.onnx"

IMAGE_PATH = "known_faces/Karunendra.jpeg"
OUTPUT_FILE = "known_faces/embeddings.npz"

detector = cv2.FaceDetectorYN.create(
    MODEL_DETECTOR,
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)

recognizer = cv2.FaceRecognizerSF.create(
    MODEL_RECOGNIZER,
    ""
)

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Could not read image.")
    exit()

h, w = image.shape[:2]

detector.setInputSize((w, h))

_, faces = detector.detect(image)

if faces is None:
    print("No face detected.")
    exit()

face = faces[0]

aligned = recognizer.alignCrop(image, face)

embedding = recognizer.feature(aligned)

np.savez(
    OUTPUT_FILE,
    names=np.array(["Karunendra"]),
    embeddings=np.array([embedding])
)

print("Face registered successfully.")
print("Embedding saved to:", OUTPUT_FILE)