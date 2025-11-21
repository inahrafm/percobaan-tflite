import cv2
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("yolov8n.onnx")

input_name = session.get_inputs()[0].name

def preprocess(frame):
    img = cv2.resize(frame, (640, 640))
    img = img[:, :, ::-1]  # BGR → RGB
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC → CHW
    img = np.expand_dims(img, axis=0)
    return img

stream_url = "https://pelindung.bandung.go.id:3443/video/HIKSVISION/Dagcik.m3u8"
cap = cv2.VideoCapture(stream_url)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    inp = preprocess(frame)

    preds = session.run(None, {input_name: inp})[0]

    # TODO: decode output + draw boxes
    # (saya bisa bantu kalau mau)

    cv2.imshow("ONNX YOLO", frame)
    if cv2.waitKey(1) == ord('q'):
        break
