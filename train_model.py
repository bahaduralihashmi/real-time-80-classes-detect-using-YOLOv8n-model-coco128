from ultralytics import YOLO

model = YOLO('yolov8n.pt')

model.train(data="coco128.yaml",
            epochs=5, imgsz=640, batch=16, device="cpu", name="coco128", exist_ok=True, show=True, verbose=True, workers=8, results=True,
            optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=0.0005, box=7.5
            )
#yolo export model=C:\Users\BAHADUR_ALI\Desktop\Facial_Expression\yolo\yolov8n-coco128\weights\best.pt format=onnx
#yolo export model="C:/Users/BAHADUR_ALI/Desktop/Facial_Expression/yolo/yolov8n-coco128/weights/best.pt" format=tflite int8=True data="C:/Users/BAHADUR_ALI/Desktop/datasets/coco128/coco128.yaml"
