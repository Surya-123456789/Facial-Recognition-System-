import cv2
import numpy as np
from pathlib import Path
from face_utils import DATASET_DIR, MODEL_PATH
import logging

log = logging.getLogger(__name__)

def train_model():
    faces, labels = [], []
    label_map = {}
    label_counter = 0

    if not DATASET_DIR.exists():
        log.error("Dataset directory not found.")
        return False

    # Iterate over persons
    for person_dir in DATASET_DIR.iterdir():
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        if name not in label_map:
            label_map[name] = label_counter
            label_counter += 1

        for img_file in person_dir.glob("*.jpg"):
            img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            labels.append(label_map[name])

    if len(faces) == 0:
        log.error("No training images found. Add samples under data/dataset/<person>.")
        return False

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(str(MODEL_PATH))

    # Save labels mapping
    with open(DATASET_DIR / "labels.txt", "w") as f:
        for name, idx in label_map.items():
            f.write(f"{name},{idx}\n")

    return True
