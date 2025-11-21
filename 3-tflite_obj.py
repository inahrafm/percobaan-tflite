import cv2
import numpy as np
import tensorflow as tf
tflite = tf.lite

# ----------------------------
# LOAD MODEL TFLITE
# ----------------------------
interpreter = tflite.Interpreter(
    model_path="/Users/krubuks/Documents/Projects/02-Kuliah/cctv-iot2/yolov8n_saved_model/yolov8n_float32.tflite"
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

INPUT_W = input_details[0]['shape'][2]
INPUT_H = input_details[0]['shape'][1]


# ----------------------------
# PREPROCESS
# ----------------------------
def preprocess(frame):
    img = cv2.resize(frame, (INPUT_W, INPUT_H))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, 0)
    return img


# ----------------------------
# YOLOv8 POSTPROCESS
# preds shape = (1, 84, 8400)
# ----------------------------
def postprocess(preds, orig_w, orig_h, conf_thres=0.25, iou_thres=0.45):
    preds = preds[0]  # remove batch → (84, 8400)

    # Extract components
    boxes = preds[0:4, :]      # (4, 8400)
    objectness = preds[4, :]   # (8400,)
    class_scores = preds[5:, :]  # (80, 8400)

    # Apply sigmoid
    objectness = 1 / (1 + np.exp(-objectness))
    class_scores = 1 / (1 + np.exp(-class_scores))

    # Compute confidence = obj × class_score
    class_ids = np.argmax(class_scores, axis=0)
    class_conf = class_scores[class_ids, range(8400)]
    final_conf = objectness * class_conf

    # Filter by conf threshold
    mask = final_conf > conf_thres
    if not np.any(mask):
        return []

    boxes = boxes[:, mask]       # (4, N)
    final_conf = final_conf[mask]
    class_ids = class_ids[mask]

    # Decode xywh → xyxy
    cx, cy, w, h = boxes
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    # Scale back to original image size
    x1 *= orig_w
    x2 *= orig_w
    y1 *= orig_h
    y2 *= orig_h

    # Stack detections
    dets = np.stack([x1, y1, x2, y2, final_conf, class_ids], axis=1)

    # NMS
    indices = cv2.dnn.NMSBoxes(
        bboxes=dets[:, :4].tolist(),
        scores=dets[:, 4].tolist(),
        score_threshold=conf_thres,
        nms_threshold=iou_thres
    )

    # Normalize output so always Nx1
    if isinstance(indices, tuple) or len(indices) == 0:
        return []

    indices = np.array(indices).reshape(-1)   # jadikan 1D array
    return dets[indices]



# ----------------------------
# STREAM
# ----------------------------
stream_url = "https://pelindung.bandung.go.id:3443/video/HIKSVISION/Dagcik.m3u8"
cap = cv2.VideoCapture(stream_url)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal baca frame")
        break

    ih, iw, _ = frame.shape

    inp = preprocess(frame)

    interpreter.set_tensor(input_details[0]['index'], inp)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])

    dets = postprocess(preds, iw, ih)

    # DRAW BOXES
    for x1, y1, x2, y2, conf, cls in dets:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        label = f"{int(cls)} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("YOLOv8 TFLite Stream", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
