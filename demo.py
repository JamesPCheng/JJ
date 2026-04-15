from ultralytics import YOLO
import cv2


MODEL_NAME = "yolov8n.pt"
DOG_CLASS_NAME = "dog"
CONFIDENCE_THRESHOLD = 0.4
WINDOW_TITLE = "Dog Detector"


def main() -> None:
    model = YOLO(MODEL_NAME)
    webcam = cv2.VideoCapture(0)

    if not webcam.isOpened():
        raise RuntimeError("Could not open webcam.")

    try:
        while True:
            ok, frame = webcam.read()
            if not ok:
                break

            results = model.predict(
                source=frame,
                conf=CONFIDENCE_THRESHOLD,
                verbose=False,
            )

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue

                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    if class_name != DOG_CLASS_NAME:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    label = f"{class_name} {confidence:.2f}"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        webcam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
