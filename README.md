# Intelligent Exercise Recognition and Repetition Counting

An AI-based system for real-time physical exercise recognition and repetition counting using Human Pose Estimation and Machine Learning.

## Overview

This project detects physical exercises from a webcam using **MediaPipe Pose** and classifies them with Machine Learning models. It also counts repetitions for push-ups and squats based on joint angle analysis.

## Features

- Real-time human pose estimation
- Exercise recognition from webcam input
- Support for multiple classification models:
  - Multilayer Perceptron (MLP)
  - Support Vector Machine (SVM)
  - Random Forest (RF)
- Automatic repetition counting for:
  - Push-ups
  - Squats
- Real-time visual feedback with skeletal overlay

## Technologies

- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Pandas

## Dataset

The models were trained using the **MMFit** dataset, containing annotated physical exercises represented through human pose keypoints.

## Results

| Model | Accuracy |
|--------|----------|
| MLP | **98.0%** |
| SVM | **93.8%** |
| Random Forest | **84.2%** |

The repetition counting module achieved **100% accuracy** for push-ups and squats under the tested conditions.

## Project Structure

```
├── models/          # Trained models
├── notebooks/       # Training notebooks
├── src/             # Application source code
├── images/          # Screenshots and diagrams
└── README.md
```

## Future Improvements

- Support for multiple people
- Repetition counting for additional exercises
- Improved robustness in challenging environments
- Integration of temporal deep learning models
