# Face Mask Detection (Python)

This project contains code to **train** a face mask classifier and **detect** face masks in real-time using your webcam.

## Structure
- `train_mask_detector.py` — Train a mask detector model from a dataset
- `detect_mask_webcam.py` — Run real-time detection using webcam (requires trained model `mask_detector.model`)
- `utils.py` — helper functions for preprocessing and plotting
- `requirements.txt` — Python packages

## Dataset format (if you want to train)
Create a `dataset` folder with this structure:
```
dataset/
  train/
    with_mask/
    without_mask/
  val/
    with_mask/
    without_mask/
```
Each class folder should contain images.

## Quick start

1. Create a virtual environment and install requirements:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

2. Train (optional — required if you don't have `mask_detector.model`):
```bash
python train_mask_detector.py --dataset dataset --model mask_detector.model --epochs 10 --batch-size 32
```
This will save `mask_detector.model` in the project folder.

3. Run real-time detection:
```bash
python detect_mask_webcam.py --model mask_detector.model
```

## Notes
- The detection pipeline uses OpenCV's Haar Cascade (bundled with `opencv-python`) to detect faces.
- The classifier uses a MobileNetV2 base and trains a small head on top. If you don't have a dataset, you'll need to provide images to train, or obtain a pre-trained model and place it as `mask_detector.model`.
- If GPU is available and configured (TensorFlow), training will be faster.

