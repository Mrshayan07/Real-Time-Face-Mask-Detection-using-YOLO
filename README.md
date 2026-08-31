# 🛡️ Real-Time Face Mask Detection using YOLOv8

A real-time **Face Mask Detection** system built with **YOLOv8s** and **OpenCV**. The model is trained on the Kaggle Face Mask Detection dataset to detect three categories: `with_mask`, `without_mask`, and `mask_weared_incorrect`.

The project covers the complete object detection workflow, from dataset preparation and Pascal VOC annotation conversion to YOLO training, validation, image inference, and real-time webcam detection.

---

## 🚀 Project Highlights

* Custom YOLO dataset preparation from XML annotations
* Pascal VOC → YOLO annotation conversion
* Train/validation split
* YOLOv8s transfer learning
* 3-class face mask detection
* Image-based inference
* Real-time webcam inference
* Confidence threshold control
* Model validation and evaluation

---

## 📊 Dataset

This project uses the **Face Mask Detection** dataset from Kaggle by `andrewmvd`.

**Source:** `andrewmvd/face-mask-detection`

The original dataset contains images with Pascal VOC-style XML annotations. These annotations were converted into YOLO format before training.

### Dataset Classes

| Class ID | Class                   |
| -------: | ----------------------- |
|        0 | `with_mask`             |
|        1 | `without_mask`          |
|        2 | `mask_weared_incorrect` |

---

## 🔄 Data Preparation Pipeline

```text
Kaggle Dataset
      ↓
Images + XML Annotations
      ↓
Train / Validation Split
      ↓
Pascal VOC XML Parsing
      ↓
YOLO Annotation Conversion
      ↓
YOLO Dataset Structure
      ↓
YOLOv8s Training
```

### YOLO Dataset Structure

```text
dataset_yolo/
│
├── images/
│   ├── train/
│   └── val/
│
└── labels/
    ├── train/
    └── val/
```

Each YOLO label follows:

```text
class_id x_center y_center width height
```

with normalized bounding-box coordinates.

---

## 🧠 Model

The project uses **YOLOv8s**, a pretrained YOLO model from Ultralytics.

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
```

The pretrained model is fine-tuned on the custom face mask detection dataset.

---

## ⚙️ Training Configuration

| Parameter  | Value               |
| ---------- | ------------------- |
| Model      | YOLOv8s             |
| Task       | Object Detection    |
| Epochs     | 100                 |
| Image Size | 768 × 768           |
| Batch Size | 16                  |
| Patience   | 20                  |
| Cache      | True                |
| Classes    | 3                   |
| Optimizer  | Ultralytics default |

Training command:

```python
results = model.train(
    data="/content/mask.yaml",
    epochs=100,
    imgsz=768,
    batch=16,
    patience=20,
    cache=True
)
```

---

## 📈 Results

The trained model generates the following weights:

```text
runs/
└── detect/
    └── train/
        └── weights/
            ├── best.pt
            └── last.pt
```

### Best Model

`best.pt` is used for inference because it represents the best-performing checkpoint selected during training.

> **Note:** Exact Precision, Recall, mAP@50, and mAP@50-95 values are not listed here because they were not recorded in the project output provided. They can be added after running `model.val()` and recording the resulting metrics.

---

## 🔍 Image Inference

The trained model can perform detection on individual images.

```python
from ultralytics import YOLO

model = YOLO("best.pt")

results = model(
    "test_image.png",
    conf=0.25
)

annotated_image = results[0].plot()
```

The output contains:

* Bounding boxes
* Detected class names
* Confidence scores

---

## 📷 Real-Time Webcam Detection

For real-time detection, OpenCV is used to capture webcam frames.

```python
from ultralytics import YOLO
import cv2

model = YOLO("best.pt")

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(
        frame,
        conf=0.25,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow(
        "Real-Time Face Mask Detection",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("x"):
        break

cap.release()
cv2.destroyAllWindows()
```

Press **`X`** to exit the application.

---

## 🖼️ Project Results / Screenshots

### Dataset Sample

Add your dataset visualization screenshot here:

```markdown
![Dataset Sample](screenshots/dataset_sample.png)
```

### Training Results

Add the YOLO training results screenshot:

```markdown
![Training Results](screenshots/training_results.png)
```

### Image Detection

Add the detected image:

```markdown
![Image Detection](screenshots/image_detection.png)
```

### Real-Time Webcam Detection

Add a screenshot of the webcam detection:

```markdown
![Webcam Detection](screenshots/webcam_detection.png)
```

### Recommended Screenshot Structure

```text
face-mask-detection-yolo/
│
├── screenshots/
│   ├── dataset_sample.png
│   ├── training_results.png
│   ├── image_detection.png
│   └── webcam_detection.png
│
├── notebooks/
│   └── face_mask_detection_yolo.ipynb
│
├── src/
│   └── face_mask_detection.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠️ Technologies Used

* **Python**
* **PyTorch**
* **Ultralytics YOLOv8**
* **OpenCV**
* **Scikit-learn**
* **NumPy**
* **Pandas**
* **XML / Pascal VOC**
* **Google Colab**
* **Kaggle Dataset**

---

## 📦 Installation

```bash
pip install ultralytics opencv-python scikit-learn lxml
```

For webcam inference:

```bash
pip install ultralytics opencv-python
```

---

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/face-mask-detection-yolo.git
cd face-mask-detection-yolo
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the trained `best.pt` model inside the project directory and run:

```bash
python src/face_mask_detection.py
```

---

## 📁 Project Structure

```text
face-mask-detection-yolo/
│
├── notebooks/
│   └── face_mask_detection_yolo.ipynb
│
├── src/
│   └── face_mask_detection.py
│
├── screenshots/
│   ├── dataset_sample.png
│   ├── training_results.png
│   ├── image_detection.png
│   └── webcam_detection.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🎯 Key Concepts Demonstrated

* Object Detection
* YOLOv8
* Transfer Learning
* Computer Vision
* Dataset Preparation
* Pascal VOC Annotation
* YOLO Annotation Format
* Bounding Boxes
* Train/Validation Split
* Model Training
* Model Validation
* Real-Time Inference
* OpenCV
* Deep Learning

---

## 🔮 Future Improvements

* Add Precision, Recall and mAP metrics
* Add confusion matrix and per-class evaluation
* Deploy the model as a FastAPI service
* Create a Streamlit/Gradio interface
* Optimize inference speed
* Deploy the model for edge devices

---

## 👨‍💻 Author

**Shayan Ahmed**

**AI / Machine Learning Engineer**

📧 [iamshayanjaved@gmail.com](mailto:iamshayanjaved@gmail.com)

---

## ⭐ Acknowledgement

Dataset used in this project:

**Face Mask Detection Dataset — Kaggle (`andrewmvd/face-mask-detection`)**

The project uses the dataset for educational and machine learning experimentation purposes.
