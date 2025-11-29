import cv2
from ultralytics import YOLO

# Load your trained YOLO model (.pt file)
model = YOLO(r"C:\Users\BAHADUR_ALI\Desktop\Facial_Expression\yolo\yolov8n-coco128\weights\best.pt")   # Replace with your custom .pt model path
#video = r".mp4"

# Initialize webcam
# 0 = default camera
cap = cv2.VideoCapture(0) #video for video file

if not cap.isOpened():
    raise RuntimeError("Failed to access webcam")

# Live inference loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Perform YOLO inference
    results = model.predict(frame, conf=0.5, imgsz=640)

    # Render predictions onto frame
    annotated_frame = results[0].plot()

    # Display live window
    cv2.imshow("YOLO Live Detection", annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
