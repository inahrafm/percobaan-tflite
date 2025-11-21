import cv2
from ultralytics import YOLO

# 1. Load model YOLO (bisa ganti "yolov8n.pt" ke model lain)
model = YOLO("yolov8n.pt")

# 2. Open video stream
stream_url = "https://pelindung.bandung.go.id:3443/video/HIKSVISION/Dagcik.m3u8"
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Gagal membuka stream.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari stream.")
        break

    # 3. Jalankan inference YOLO
    results = model(frame)  # return list of results

    # 4. Visualisasi hasil
    annotated_frame = results[0].plot()

    cv2.imshow("Object Detection - Stream", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
