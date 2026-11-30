# AI-Based Object Detection to Speech

An AI-powered application that detects objects in an image, identifies their spatial positions, generates a natural-language description, and converts it into speech.

## Features

- **Object Detection:** Detects objects using the DETR (Detection Transformer) model.
- **Bounding Box Visualization:** Draws bounding boxes and labels around detected objects.
- **Spatial Awareness:** Identifies the approximate position of objects (left, center, right, upper, lower).
- **Natural Language Description:** Converts object detections into descriptive sentences.
- **Text-to-Speech:** Generates spoken descriptions using a VITS model.
- **Web Interface:** Interactive image upload and results using Gradio.

## Tech Stack

- Python
- Hugging Face Transformers
- DETR (ResNet-50)
- VITS (Text-to-Speech)
- Gradio
- Pillow
- NumPy
- SciPy
- Phonemizer
- eSpeak NG

## How It Works

1. Upload an image through the Gradio interface.
2. The DETR model detects objects in the image.
3. Bounding boxes are drawn around the detected objects.
4. The positions of objects are estimated based on their bounding box centers.
5. Detected objects are converted into natural-language descriptions.
6. The VITS model generates audio from the description.
7. The application displays the processed image, description, and generated audio.

## Demo

[Watch the full demo with audio](https://github.com/user-attachments/assets/fd5b832c-97d7-486a-9ba3-58164651fa02)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Object-Detection-to-Speech.git
cd Object-Detection-to-Speech
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install eSpeak NG

Phonemizer requires eSpeak NG for phoneme generation.

Download and install eSpeak NG for Windows:
https://github.com/espeak-ng/espeak-ng/releases

Configure the paths to your eSpeak NG installation if required.

### 5. Download the models

The application uses:

- Object Detection: `facebook/detr-resnet-50`
- Text-to-Speech: `kakao-enterprise/vits-ljs`

The models must be downloaded before running the application.

## Usage

Run the application:

```bash
python object_detector.py
```

Open the Gradio URL displayed in the terminal, upload an image, and view the detected objects along with their spatial descriptions and generated speech.


## Future Improvements

- Improve spatial descriptions and object relationships.
- Support more natural narration.
- Improve detection accuracy for complex images.
- Deploy the application for public access.

## Author

Nabhaan Abdullah
