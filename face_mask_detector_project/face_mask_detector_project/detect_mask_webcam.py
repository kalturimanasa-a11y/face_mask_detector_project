import cv2
import numpy as np
import argparse
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

def detect_and_predict_mask(frame, face_cascade, model):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                          minNeighbors=5, minSize=(60,60),
                                          flags=cv2.CASCADE_SCALE_IMAGE)
    faces_list = []
    locs = []
    preds = []

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        if face.size == 0:
            continue
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224,224))
        face = img_to_array(face)
        face = preprocess_input(face)
        faces_list.append(face)
        locs.append((x, y, w, h))

    if len(faces_list) > 0:
        faces_np = np.array(faces_list, dtype='float32')
        preds = model.predict(faces_np, batch_size=32)
    return locs, preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to trained mask detector model")
    ap.add_argument("--camera", type=int, default=0, help="camera device index")
    args = ap.parse_args()

    print("[INFO] loading model...")
    model = load_model(args.model)

    # use Haar cascade included with OpenCV
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        raise RuntimeError("Could not load haarcascade xml. Check OpenCV installation.")

    print("[INFO] starting video stream...")
    vs = cv2.VideoCapture(args.camera)
    if not vs.isOpened():
        raise RuntimeError("Could not open video device.")

    while True:
        ret, frame = vs.read()
        if not ret:
            break
        orig = frame.copy()
        locs, preds = detect_and_predict_mask(frame, face_cascade, model)

        for (box, pred) in zip(locs, preds):
            (x, y, w, h) = box
            (mask, withoutMask) = pred
            label = "Mask" if mask > withoutMask else "No Mask"
            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            label_text = f"{label}: {max(mask, withoutMask)*100:.2f}%"

            cv2.putText(frame, label_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        cv2.imshow("Face Mask Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    vs.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
