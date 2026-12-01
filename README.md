# Fire and Smoke Detection Using YOLO11

## 📌 Project Description

The **Fire and Smoke Detection System** is a Deep Learning-based object detection project that uses the **YOLO11 (You Only Look Once) model** to identify and locate Fire and Smoke in images and video frames.

The project involves dataset preparation, image annotation, model training, object detection, model evaluation, and application development.

The trained YOLO11 model detects two object classes:

- **Fire**
- **Smoke**

The project also explores the integration of **MediaPipe** for camera-based detection workflows and uses OpenCV for image processing.

### Why is it useful?

Early identification of fire and smoke can help people become aware of potential fire-related situations. This project demonstrates how computer vision and object detection can be used to identify visible signs of fire and smoke in images and video.

---

# 🚀 Live Demo

The project is developed using Streamlit to provide an interactive application for Fire and Smoke Detection.

**GitHub Repository:**  
(https://firesmokedetectionyolo11-yolo11.streamlit.app/)

**Live Application:** Add your Streamlit Cloud application link here.

---

## 🎯 Project Objective

The main objective of this project is to develop an object detection system that can identify and locate:

- Fire
- Smoke

The project also aims to:

- Prepare an annotated image dataset
- Identify Fire and Smoke objects
- Train a YOLO11 object detection model
- Perform image-based object detection
- Integrate OpenCV for image processing
- Explore MediaPipe integration for camera-based detection
- Evaluate model performance
- Analyze class-wise detection results
- Develop an interactive Streamlit application
- Support webcam and video-based detection

---

## 🛠️ Technologies Used

- **Python**
- **YOLO11**
- **Ultralytics**
- **Deep Learning**
- **Convolutional Neural Network (CNN)**
- **Computer Vision**
- **OpenCV**
- **MediaPipe**
- **EasyOCR**
- **PyTorch**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **Google Colab**
- **Streamlit**
- **Streamlit WebRTC**
- **GitHub**

---

## 📸 Application Screenshots

### 🔥 Live Webcam Detection

The application provides a webcam-based interface for detecting Fire and Smoke using the trained YOLO11 model.

![Live Webcam Detection](screenshots/Live_webcam.png)

### 🎥 Video Detection

Users can upload a video and process its frames to identify Fire and Smoke.

![Video Detection](screenshots/Vedio_detection.png)

### 🔍 Video Prediction Results

The application displays the detection results with bounding boxes,
class labels, and confidence scores.

![Video Prediction1](screenshots/Vedio_prediction1.png)

![Video Prediction2](screenshots/Vedio_Prediction2.png)

### 📊 Model Evaluation and Analytics

The analytics section displays the model evaluation results, including Precision, Recall, mAP50, and mAP50-95.

![Model Analytics 1](screenshots/Analytics1.png)

![Model Analytics 2](screenshots/Analytics2.png)

### ℹ️ About Project

The application provides information about the project, technologies, model details, and evaluation.

![About Project 1](screenshots/About_project1.png)

![About Project 2](screenshots/About_project2.png)

![About Project 3](screenshots/About_project3.png)

---

## 🤖 Deep Learning Model

The project uses **YOLO11n (YOLO11 Nano)** for object detection.

YOLO11 is a deep learning-based object detection model that identifies objects and predicts their locations using bounding boxes.

The model was configured to detect two classes:

1. Fire
2. Smoke

### Model Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Task | Object Detection |
| Number of Classes | 2 |
| Image Size | 640 × 640 |
| Epochs | 30 |
| Batch Size | 8 |
| Patience | 15 |
| Workers | 2 |
| Model Weights | `best.pt` |

The trained model weights were saved as:

```text
best.pt
```

The saved model is loaded for prediction and evaluation without requiring training again.

---

## 📊 Dataset

The project uses an annotated image dataset containing Fire and Smoke images.

The dataset is organized into three main splits:

- Training dataset
- Validation dataset
- Testing dataset

Each dataset split contains:

- `images` – Images used for model training and evaluation.
- `labels` – Corresponding object annotation files.

### Dataset Classes

The dataset contains two object classes:

| Class ID | Class Name |
|---|---|
| 0 | Fire |
| 1 | Smoke |

### Dataset Structure

```text
dataset/
│
├── train/
│   ├── images/
│   └── labels/
│
├── valid/
│   ├── images/
│   └── labels/
│
└── test/
    ├── images/
    └── labels/
```

The notebook's dataset configuration specifies the following image counts in its training and validation outputs:

| Dataset Split | Number of Images |
|---|---:|
| Training | 7,001 |
| Validation | 2,001 |
| Testing | Configured in the dataset |

The dataset configuration uses the following class names:

```yaml
nc: 2
names:
  - Fire
  - Smoke
```

---

## 🔍 Dataset Inspection

The dataset was inspected before model training to verify its folder structure and annotation configuration.

The inspection process included:

- Checking the training folder
- Checking the validation folder
- Checking the testing folder
- Verifying image and label directories
- Checking the dataset YAML configuration
- Verifying the number of classes
- Checking the class names

The dataset was configured using a `data.yaml` file.

---

## 🧹 Data Preprocessing

The following dataset preparation steps were performed:

- Extracting the dataset
- Organizing training, validation, and testing folders
- Preparing image and label directories
- Creating the `data.yaml` configuration file
- Defining the number of classes
- Defining class names
- Preparing the dataset for YOLO11 training

The dataset annotations are used by YOLO11 to learn the locations of Fire and Smoke objects.

---

## 🎯 Object Detection and Model Training

The YOLO11n model was initialized using the Ultralytics library.

The model was trained using the configured dataset.

### Training Configuration

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.train(
    data="/content/data.yaml",
    epochs=30,
    imgsz=640,
    batch=8,
    patience=15,
    workers=2
)
```

After training, the best model weights were loaded for prediction:

```python
fine_tuned_model = YOLO("best.pt")
```

The trained model was used to detect Fire and Smoke in input images.

---

# 🔄 Overall Deep Learning Workflow

The project follows the following workflow:

```text
Dataset Collection
        ↓
Dataset Annotation
        ↓
Dataset Preparation
        ↓
Train / Validation / Test Split
        ↓
Data Configuration
        ↓
YOLO11 Model Initialization
        ↓
Model Training
        ↓
Best Model Selection
        ↓
Image Prediction
        ↓
Model Evaluation
        ↓
Streamlit Application
        ↓
Fire and Smoke Detection
```

---

# 🧠 Image Detection

The trained YOLO11 model was tested using an input image.

The model predicts:

- Detected object class
- Confidence score
- Bounding box coordinates

The detected objects are displayed with bounding boxes.

### Prediction Code

```python
results = fine_tuned_model.predict(
    source=img,
    conf=0.25,
    save=True
)

results[0].show()
```

The model can identify multiple objects in a single image.

---

# ⚙️ MediaPipe and OpenCV Integration

**MediaPipe** and **OpenCV** were included in the notebook as part of the camera-based detection workflow.

### MediaPipe

MediaPipe was installed and imported to support the camera-based computer vision workflow.

### OpenCV

OpenCV is used for image processing and handling image frames.

### YOLO11

The trained YOLO11 model performs Fire and Smoke object detection.

The notebook demonstrates loading the trained model and performing image prediction. The complete live-camera processing workflow depends on the application implementation.

---

# 📈 Model Evaluation

The trained YOLO11 model was evaluated using the validation dataset.

The following evaluation metrics were used:

- Precision
- Recall
- mAP50
- mAP50-95

### What do these metrics indicate?

- **Precision:** Measures how many predicted objects were correctly detected.
- **Recall:** Measures how many actual objects were successfully detected.
- **mAP50:** Measures detection performance at an Intersection over Union (IoU) threshold of 0.50.
- **mAP50-95:** Measures detection performance across multiple IoU thresholds.

---

## 📊 Overall Model Evaluation Results

The following results were obtained from the validation process:

| Evaluation Metric | Score |
|---|---:|
| Precision | 70.46% |
| Recall | 57.74% |
| mAP50 | 65.23% |
| mAP50-95 | 35.88% |

---

## 📊 Class-Wise Evaluation Results

The model was also evaluated separately for Fire and Smoke detection.

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Fire | 76.15% | 72.02% | 78.17% | 45.59% |
| Smoke | 64.77% | 43.45% | 52.30% | 26.18% |

### Evaluation Observation

The model performs better in detecting **Fire** compared with **Smoke**.

Smoke detection has lower Recall and mAP scores, indicating that some actual Smoke objects may be missed during prediction.

The model may require further improvement to detect difficult cases such as thin smoke, small flames, and unclear objects.

---

# 🏆 Final Trained Model

After training the YOLO11n model, the best-performing model weights were saved and used for further prediction and evaluation.

### Final Model

**YOLO11n**

### Model File

```text
best.pt
```

### Detection Classes

```text
Fire
Smoke
```

### Image Size

```text
640 × 640
```

### Training Epochs

```text
30
```

The trained model is reused for detection instead of performing the training process every time the application runs.

---

# 🌐 Streamlit Deployment

The trained YOLO11 model was integrated into a **Streamlit web application**.

The application provides an interactive interface for Fire and Smoke Detection.

### Application Features

- Live Webcam Detection
- Video Upload and Detection
- Model Evaluation Analytics
- About Project Information

### Prediction Output

The application displays detected objects with bounding boxes and confidence scores.

The detection classes are:

```text
Fire
```

```text
Smoke
```

The application also supports processing uploaded videos and displaying the processed output.

---

# 💻 How to Run the Project Locally

## 1. Clone the Repository

```bash
git clone https://github.com/shreyagoudarigela-maker/fire_smoke_detection_YOLO11.git
```

## 2. Open the Project Folder

```bash
cd fire_smoke_detection_YOLO11
```

## 3. Create a Virtual Environment

```bash
python -m venv venv
```

## 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

## 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

## 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 📁 Project Structure

```text
Fire_smoke_detection/
│
├── model/
│   └── best.pt
│
├── test_videos/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

### File Description

| File / Folder | Description |
|---|---|
| `app.py` | Streamlit application for Fire and Smoke Detection |
| `model/best.pt` | Trained YOLO11 model weights |
| `requirements.txt` | Required Python libraries |
| `test_videos/` | Local test videos |
| `README.md` | Project documentation |
| `.gitignore` | Files and folders excluded from GitHub |

---

# 🔮 Prediction Workflow

The application follows the following detection process:

```text
Input Image / Webcam / Video
          ↓
Frame Processing
          ↓
OpenCV
          ↓
Trained YOLO11 Model
          ↓
Object Detection
          ↓
Class Identification
          ↓
Bounding Boxes and Confidence Scores
          ↓
Fire / Smoke Detection Output
```

---

# 📌 Key Features

- Fire and Smoke object detection
- YOLO11n deep learning model
- CNN-based object detection
- Annotated image dataset
- Training and validation dataset preparation
- Image-based object detection
- Bounding box prediction
- Confidence score display
- OpenCV integration
- MediaPipe setup for camera-based workflow
- Model evaluation using Precision and Recall
- mAP50 and mAP50-95 evaluation
- Class-wise performance analysis
- Confusion matrix visualization
- Trained model saved as `best.pt`
- Live webcam detection interface
- Video upload and detection
- Streamlit application
- GitHub project repository

---

# 🎓 Project Information

### Project Type

**Deep Learning and Computer Vision Project**

### Problem Type

**Object Detection**

### Model

```text
YOLO11n
```

### Number of Classes

```text
2
```

### Target Classes

```text
0 → Fire
1 → Smoke
```

### Training Epochs

```text
30
```

### Image Size

```text
640 × 640
```

### Model File

```text
best.pt
```

### Overall Precision

```text
70.46%
```

### Overall Recall

```text
57.74%
```

### mAP50

```text
65.23%
```

### mAP50-95

```text
35.88%
```

### Deployment

```text
Streamlit
```

---

## 🚀 Future Improvements

- Improve Smoke detection performance.
- Increase Recall for both Fire and Smoke classes.
- Experiment with additional YOLO model sizes.
- Improve detection of small flames and thin smoke.
- Expand the dataset with more varied images.
- Improve detection in low-light conditions.
- Further develop MediaPipe-based live camera processing.
- Improve real-time detection speed.
- Add alert notifications when Fire or Smoke is detected.
- Improve the application interface and analytics.
- Evaluate the model using additional real-world videos.

---

# 📜 Conclusion

The **Fire and Smoke Detection System** demonstrates the application of Deep Learning and Computer Vision for identifying Fire and Smoke using the YOLO11 object detection model.

The project involved **dataset preparation, image annotation, model training, image prediction, and model evaluation**.

The YOLO11n model was trained for 30 epochs with an image size of 640 × 640. The trained model was evaluated using Precision, Recall, mAP50, and mAP50-95.

The model achieved an overall Precision of **70.46%**, Recall of **57.74%**, mAP50 of **65.23%**, and mAP50-95 of **35.88%**.

The class-wise evaluation showed that the model performs better on Fire detection than Smoke detection. Further improvements can help increase detection performance, particularly for Smoke.

The trained model was integrated into a **Streamlit application**, providing an interactive interface for image, webcam, and video-based Fire and Smoke Detection.

# 👩‍💻 Author

**Shreya**

B.Tech in Computer Science and Engineering  
Specialization: Artificial Intelligence and Machine Learning

LinkedIn: https://www.linkedin.com/in/shreya-arigela

GitHub: (https://github.com/shreyagoudarigela-maker/fire_smoke_detection_YOLO11.git)
