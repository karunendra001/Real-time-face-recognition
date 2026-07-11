\# Real-Time Face Recognition System using OpenCV



\## Project Overview



This project implements a real-time face recognition system using OpenCV's Deep Neural Network (DNN) models.



The system detects faces from a webcam using the YuNet face detector and recognizes registered users using the SFace face recognition model.



\---



\## Features



\- Real-time webcam face detection

\- Accurate face recognition

\- Unknown face detection

\- DNN-based YuNet face detector

\- SFace face recognition model

\- OpenCV implementation

\- Fast and efficient performance



\---



\## Technologies Used



\- Python 3.14

\- OpenCV 4.13

\- NumPy

\- YuNet Face Detection

\- SFace Face Recognition



\---



\## Project Structure



```

Face detector/

│

├── face\_detector.py

├── recognize.py

├── register\_face.py

├── requirements.txt

├── README.md

│

├── models/

│   ├── face\_detection\_yunet\_2023mar.onnx

│   └── face\_recognition\_sface\_2021dec.onnx

│

└── known\_faces/

&#x20;   ├── Karunendra.jpeg

&#x20;   └── embeddings.npz

```



\---



\## Installation



Install the required packages:



```bash

pip install -r requirements.txt

```



\---



\## How to Register a Face



Place your image inside the `known\_faces` folder.



Example:



```

known\_faces/

└── Karunendra.jpeg

```



Run:



```bash

python register\_face.py

```



This creates:



```

embeddings.npz

```



\---



\## Run the Face Recognition System



```bash

python recognize.py

```



The webcam will start.



If a registered face is detected, the person's name is displayed.



Unknown faces are labeled as \*\*Unknown\*\*.



Press \*\*Q\*\* to exit.



\---



\## Requirements



\- Python 3.14

\- Webcam

\- OpenCV

\- NumPy



\---



\## Author



Karunendra

