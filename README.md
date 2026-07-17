#  Real-Time Facial Emotion Recognition using CNN

A deep learning project that detects human facial emotions in real time using a Convolutional Neural Network (CNN), TensorFlow, and OpenCV. The model is trained on the FER2013 dataset and predicts seven facial emotions from live webcam input.

---

##  Features

-  Real-time emotion detection using webcam
-  Detects 7 facial emotions
-  CNN trained on FER2013 dataset
-  Face detection using Haar Cascade
-  Confidence score displayed for each prediction
-  Complete training notebook included
-  Deployable using Python and OpenCV

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Google Colab
- VS Code

---

##  Dataset

**FER2013 (Facial Expression Recognition 2013)**

The dataset contains grayscale facial images of size **48×48 pixels** belonging to seven emotion classes.

### Emotion Classes

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

---

##  CNN Architecture

The custom CNN consists of:

- 4 Convolutional Layers
- Batch Normalization
- MaxPooling
- Dropout
- Fully Connected Dense Layer
- Softmax Output Layer

Input Shape:

48 × 48 × 1

Output:

7 Emotion Classes

---

##  Model Performance

| Metric | Value |
|---------|-------|
| Test Accuracy | **50.55%** |
| Loss | **1.3013** |

The model performs well for Happy and Neutral expressions while providing a strong baseline for real-time facial emotion recognition. Future improvements can be achieved using transfer learning models such as MobileNetV2 or EfficientNet.

---

##  Project Structure

```text
Emotion-Recognition-CNN/
│
├── emotion_model.hdf5
├── Emotion_Recognition_Training.ipynb
├── real_time_detection.py
├── haarcascade_frontalface_default.xml
├── README.md
├── requirements.txt
└── .gitignore
```



##  Training

The CNN was trained using:

- Adam Optimizer
- Categorical Crossentropy Loss
- EarlyStopping
- ReduceLROnPlateau
- ModelCheckpoint

Training notebook:

```
Emotion_Recognition_Training.ipynb
```

---

##  Future Improvements

- Increase model accuracy using Transfer Learning
- Face alignment before prediction
- Better handling of low-light conditions
- Real-time FPS optimization
- Deploy as a web application using Flask or Streamlit

---

##  Author

Uttam Gupta

