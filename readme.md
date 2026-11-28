# Push-Up Form Analyzer

A computer vision project that analyzes push-up form using **MediaPipe Pose Landmarker**. It tracks body landmarks, evaluates joint angles and movement, and provides visual feedback to help identify form issues.

## Features

- Real-time pose detection using a webcam
- Video upload and analysis
- Body landmark visualization
- Joint angle and distance calculations
- Movement analysis using shoulder and hip positions and speeds
- Basic push-up form assessment

## Tech Stack

- Python
- OpenCV
- MediaPipe
- Streamlit
- NumPy
- Matplotlib

## Setup

Clone the repository:

```bash
git clone https://github.com/Neeharika-J/Push-Up-Form-Analyzer-with-Mediapipe/tree/main
cd Push-Up-Form-Analyzer-with-Mediapipe
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Model

This project uses the MediaPipe Pose Landmarker model


## Project Links

- **Live Demo:** [Streamlit App]([YOUR_STREAMLIT_LINK](https://push-up-form-analyzer-with-mediapipe-gxnqbxemghmj74xwppkdes.streamlit.app/))
- **Project Blog:** [Read on Medium]([YOUR_MEDIUM_BLOG_LINK](https://medium.com/@neeharikajugran/everyone-does-push-ups-but-most-dont-actually-do-them-checking-form-with-joint-angles-a4279787e72f?postPublishedType=initial))

## Future Improvements

- 3D pose estimation and distance measurements
- Automatic push-up repetition counting
- Improved form assessment across different camera angles
- More detailed real-time feedback
