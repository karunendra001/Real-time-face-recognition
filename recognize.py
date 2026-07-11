import cv2
import numpy as np

DETECTOR_MODEL = "models/face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = "models/face_recognition_sface_2021dec.onnx"

EMBEDDING_FILE = "known_faces/embeddings.npz"

data = np.load(EMBEDDING_FILE, allow_pickle=True)

known_names = data["names"]
known_embeddings = data["embeddings"]

detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL,
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNIZER_MODEL,
    ""
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam.")
    exit()

print("Camera Started")
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]

    detector.setInputSize((w, h))

    _, faces = detector.detect(frame)

    if faces is not None:

        for face in faces:

            aligned_face = recognizer.alignCrop(frame, face)

            feature = recognizer.feature(aligned_face)

            best_score = -1
            best_name = "Unknown"

            for i in range(len(known_embeddings)):

                score = recognizer.match(
                    feature,
                    known_embeddings[i],
                    cv2.FaceRecognizerSF_FR_COSINE
                )

                if score > best_score:
                    best_score = score
                    best_name = known_names[i]

            x = int(face[0])
            y = int(face[1])
            w = int(face[2])
            h = int(face[3])

            if best_score > 0.363:

                color = (0,255,0)

                text = f"{best_name} {best_score:.2f}"

            else:

                color = (0,0,255)

                text = "Unknown"

            cv2.rectangle(
                frame,
                (x,y),
                (x+w,y+h),
                color,
                2
            )

            cv2.putText(
                frame,
                text,
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    cv2.imshow(
        "OpenCV Face Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows() 
