import tensorflow as tf
import cv2
import numpy as np

model = tf.saved_model.load("yolov8n_saved_model")

infer = model.signatures["serving_default"]

frame_resized = cv2.resize(frame, (640,640))
frame_input = np.expand_dims(frame_resized, axis=0).astype(np.float32)

output = infer(tf.constant(frame_input))
print(output)
