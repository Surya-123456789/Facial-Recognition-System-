import cv2
from pathlib import Path

DATASET_DIR = Path("data/dataset")
MODEL_PATH = Path("data/model.yml")

# Load Haar Cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

def detect_faces(gray_frame):
    return face_cascade.detectMultiScale(
        gray_frame, 
        scaleFactor=1.3, 
        minNeighbors=5, 
        minSize=(50, 50)
    )

def ensure_person_dir(name):
    person_dir = DATASET_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)
    return person_dir

def draw_label(img, text, x, y):
    cv2.putText(img, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

def load_labels_map():
    labels_file = DATASET_DIR / "labels.txt"
    if not labels_file.exists():
        return {}
    mapping = {}
    with open(labels_file, "r") as f:
        for line in f:
            k, v = line.strip().split(",")
            mapping[k] = int(v)
    return mapping
