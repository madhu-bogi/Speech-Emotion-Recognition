# Speech Emotion Recognition Using Deep Learning

## Project Overview

Speech Emotion Recognition (SER) is a machine learning application that identifies human emotions from speech audio.

This project aims to analyze audio signals and predict the emotional state conveyed through speech using audio feature extraction and deep learning techniques.

The application provides a web-based interface developed using Flask, HTML, CSS, and JavaScript, allowing users to interact with the speech emotion recognition system.

## Objectives

- Develop a speech-based emotion classification system.
- Extract meaningful audio features from speech signals.
- Apply deep learning techniques to recognize emotional patterns.
- Build a web application for audio input and emotion prediction.
- Explore the application of artificial intelligence in human-computer interaction.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web application framework |
| TensorFlow / Keras | Deep learning model (confirm actual framework) |
| CNN-LSTM | Model architecture (confirm implementation) |
| MFCC | Audio feature extraction |
| RAVDESS | Speech emotion dataset |
| HTML | Web page structure |
| CSS | Web page styling |
| JavaScript | Frontend interactions |

## Project Workflow

1. Audio Input: The user provides a speech audio recording.
2. Audio Preprocessing: The audio signal is loaded and prepared for analysis.
3. Feature Extraction: Relevant acoustic features, such as MFCC, are extracted.
4. Model Prediction: The trained deep learning model processes the extracted features.
5. Emotion Classification: The system predicts the emotion associated with the speech.
6. Result Display: The predicted emotion is displayed through the Flask web interface.

## Dataset

**RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)**

The RAVDESS dataset is used for speech emotion recognition research. It contains recorded speech samples representing different emotional expressions.

Dataset reference: https://zenodo.org/records/1188976

Note: Update this section with the exact dataset subset and emotion classes used in your training.

## Features

- Speech audio input.
- Audio preprocessing and feature extraction.
- Deep learning-based emotion prediction.
- Flask-based web interface.
- Emotion prediction result display.

## Project Structure

```text
Speech-Emotion-Recognition/
│
├── app.py
├── requirements.txt
├── README.md
│
├── Actor_01/
│
├── templates/
│   └── index.html
│
├── static/
│
├── model/
│   └── [trained model file]
│
└── screenshots/
    ├── home.png
    ├── audio_input.png
    └── prediction.png
```

Note: This is an illustrative structure. Adjust it to match the actual repository files.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/madhu-bogi/Speech-Emotion-Recognition.git
```

### 2. Navigate to the project directory

```bash
cd Speech-Emotion-Recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

Open the local URL displayed in your terminal, commonly:

```text
http://127.0.0.1:5000/
```

## Application Screenshots

Screenshots of the application will be added here.

| Home Page | Audio Input |
|---|---|
| Add home.png here | Add audio_input.png here |

| Emotion Prediction |
|---|
| Add prediction.png here |

## Model Performance

Add the following details after verifying the original model evaluation:

- Model architecture:
- Number of emotion classes:
- Training accuracy:
- Testing accuracy:
- Evaluation metrics:

## Applications

- Human-computer interaction
- Customer interaction analysis
- Voice-based intelligent systems
- Emotion-aware virtual assistants
- Speech analytics research

## Future Enhancements

- Improve model prediction accuracy.
- Support real-time speech emotion recognition.
- Expand the number of supported emotion classes.
- Improve performance across different speakers and recording conditions.
- Enhance the web interface and prediction visualization.

## Author

**Madhu Bogi**

GitHub: https://github.com/madhu-bogi

LinkedIn: https://www.linkedin.com/in/madhu-bogi/

---

*Academic Project – Speech Emotion Recognition*
