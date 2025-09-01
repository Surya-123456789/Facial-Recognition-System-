import cv2
from loguru import logger

from face_utils import detect_faces, load_labels_map, MODEL_PATH, draw_label


CONF_THRESHOLD = 65  # lower is better; tune 55–80 depending on your dataset


def run_rt_recognition():
    if not MODEL_PATH.exists():
        logger.error("Model not found. Train first (python trainer.py)")
        return
    labels_map = load_labels_map()
    id_to_name = {v: k for k, v in labels_map.items()}

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        logger.error("Cannot access webcam.")
        return

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h) in detect_faces(gray):
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (200, 200))
            label_id, conf = recognizer.predict(roi)
            name = id_to_name.get(label_id, "Unknown")
            text = f"{name} ({conf:.1f})" if conf <= CONF_THRESHOLD else f"Unknown ({conf:.1f})"
            color = (0, 255, 0) if conf <= CONF_THRESHOLD else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            draw_label(frame, text, x, y)
        cv2.imshow("Real‑Time Recognition (Test)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_rt_recognition()