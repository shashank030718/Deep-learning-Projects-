import cv2
from ultralytics import YOLO

# Load YOLO model (you can try yolov8n.pt or yolov8m.pt)
model = YOLO("yolov8m.pt")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Run YOLO detection
    results = model(frame)

    # Draw results
    for r in results:
        for box in r.boxes:
            conf = float(box.conf)

            if conf > 0.5:
                annotated_frame = r.plot()

    # Show output
    cv2.imshow("YOLO Real-Time Detection", annotated_frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Release resources
cap.release()
cv2.destroyAllWindows()