# Real-Time Face Mask Detection using YOLO

A real-time **Face Mask Detection** system built using a custom-trained **YOLO model** and OpenCV. The application captures frames from a webcam, performs object detection, and displays the detected classes with bounding boxes in real time.

## 🚀 Features

* Real-time webcam detection
* YOLO-based object detection
* Custom-trained `best.pt` model
* Confidence threshold control
* Real-time bounding box visualization
* OpenCV webcam integration

## 🧠 Workflow

```text
Webcam
   ↓
Capture Frame
   ↓
YOLO Model
   ↓
Object Detection
   ↓
Confidence Filtering
   ↓
Bounding Boxes
   ↓
Real-Time Display
```

## 🛠️ Technologies

* Python
* Ultralytics YOLO
* OpenCV
* PyTorch

## 📦 Installation

```bash
pip install ultralytics opencv-python
```

## ▶️ Run the Project

Place the trained model file `best.pt` in the project directory and run:

```python
from ultralytics import YOLO
import cv2

model = YOLO("best.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.25)
    annotated_frame = results[0].plot()

    cv2.imshow("Face Mask Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("x"):
        break

cap.release()
cv2.destroyAllWindows()
```

Press **`X`** to stop the webcam detection.

## ⚙️ Configuration

The detection confidence threshold can be adjusted:

```python
results = model(frame, conf=0.25)
```

For example:

```python
conf=0.50
```

A higher confidence threshold generally makes the detector more selective.

## 📁 Project Structure

```text
face-mask-detection-yolo/
│
├── best.pt
├── face_mask_detection.py
├── README.md
└── requirements.txt
```

## 🎯 Key Concepts

* Object Detection
* YOLO
* Transfer Learning
* Computer Vision
* Real-Time Inference
* Confidence Thresholding
* OpenCV
* Model Deployment

## 👨‍💻 Author

**Shayan Ahmed**

AI / Machine Learning Engineer

📧 [iamshayanjaved@gmail.com](mailto:iamshayanjaved@gmail.com)
