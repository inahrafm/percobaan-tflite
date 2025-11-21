# CCTV IoT Object Detection

Proyek ini berisi beberapa script untuk pengujian model YOLO serta konversi model ke format ONNX dan TFLite.

## Requirements

Pastikan dependensi berikut sudah terpasang:

- opencv-python
- ultralytics
- tensorflow

## Struktur File
0-object.py → Tes deteksi objek menggunakan YOLO (.pt)
1-export_model.sh → Export YOLO ke ONNX + TFLite
2-onxx_obj.py → Deteksi objek menggunakan ONNX
3-tflite_obj.py → Deteksi objek menggunakan TFLite
tensorflow_obj.py → Alternatif deteksi berbasis TensorFlow SavedModel
readme.MD
yolov8n.pt → Model YOLO asli
yolov8n.onnx → Hasil export model ONNX
yolov8n_saved_model/ → Hasil export SavedModel (TensorFlow)
calibration_image_sample_data_20x128x128x3_float32.npy → Data kalibrasi untuk TFLite


## Penjelasan Script

### 0-object.py
Tes deteksi objek menggunakan model YOLO (.pt) dengan Ultralytics.

### 1-export_model.sh
Script konversi model YOLO ke format ONNX dan TFLite.

### 2-onxx_obj.py
Menjalankan deteksi objek menggunakan model ONNX (versi ringan).

### 3-tflite_obj.py
Menjalankan deteksi objek menggunakan model TFLite.

### tensorflow_obj.py
Contoh deteksi menggunakan model TensorFlow SavedModel.