# Drowsiness Detection in Driver

A deep learning-based web application that detects drowsiness in drivers using eye image classification. Built with Flask, TensorFlow/Keras, and OpenCV.

## Project Structure

```
drowsiness_project/
├── app.py                 # Flask web application
├── train.py               # Model training script
├── prepare_dataset.py     # Dataset preparation script
├── templates/
│   └── index.html        # Frontend UI
├── static/
│   ├── uploads/          # Uploaded images (auto-created)
│   └── poppop.ai - alert sound effect.mp3
├── dataset/              # Training & test images (auto-created)
├── eye_model.h5          # Trained model (auto-generated)
├── requirements.txt
└── .gitignore
```

## How It Works

1. **prepare_dataset.py** - Splits the MRL Eye Dataset into train/test folders with open/closed eye classes
2. **train.py** - Trains a CNN model (Conv2D + MaxPooling + Dense) on the dataset
3. **app.py** - Flask web app that loads the trained model and classifies uploaded eye images as Drowsy or Non-Drowsy

## Setup

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd drowsiness_project
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate virtual environment**
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Mac/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Download the MRL Eye Dataset**
   - Download from: https://www.kaggle.com/datasets/kutaykutlu/refinedeye
   - Extract the folder as `mrlEyes_2018_01` in the project root

## How to Execute

### Step 1: Prepare the Dataset
```bash
python prepare_dataset.py
```
This creates `dataset/train` and `dataset/test` folders with `open` and `closed` subfolders.

### Step 2: Train the Model
```bash
python train.py
```
This trains the CNN model and saves it as `eye_model.h5` (takes ~10-15 minutes depending on hardware).

### Step 3: Run the Web App
```bash
python app.py
```

Open your browser and go to:
```
http://127.0.0.1:5000
```

Upload an eye image and click **INITIATE ANALYSIS** to check if the driver is drowsy.

## Technology Stack

- **Backend**: Flask
- **ML Framework**: TensorFlow / Keras
- **Image Processing**: OpenCV
- **Numerical Computing**: NumPy

## Model Architecture

- Conv2D (32 filters, 3x3, ReLU) + MaxPooling2D
- Conv2D (64 filters, 3x3, ReLU) + MaxPooling2D
- Flatten + Dense (64 units, ReLU)
- Dense (1 unit, Sigmoid)

Input: 64x64 RGB image | Output: Binary classification (Drowsy / Non-Drowsy)
