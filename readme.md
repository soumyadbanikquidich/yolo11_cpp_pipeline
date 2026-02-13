# YOLO11 Segmentation - TensorRT C++ Pipeline

GPU-accelerated YOLO11 instance segmentation using TensorRT, with real-time video inference and OpenGL display.

## Environment

* CUDA 12.6
* TensorRT 10.x
* OpenCV 4.x
* Docker: `stiqy_v2:latest`

## Quick Start

### 1. Start Docker Container

```bash
cd yolo11
./run.sh
```

### 2. Build (inside container)

```bash
cd /yolo11/build
cmake ..
make yolo11_seg -j$(nproc)
```

### 3. Run Video Inference

```bash
./yolo11_seg -v ../best_yolo11x_22_12_25.engine /workspace/AI_Keyr_test_videos/<video_file>
```

### 4. Run Image Inference

```bash
# Serialize engine from weights (if needed)
./yolo11_seg -s yolo11n-seg.wts yolo11n-seg.engine [n/s/m/l/x]

# Run inference on images
./yolo11_seg -d yolo11n-seg.engine ../images c coco.txt
```

## Config

Edit `include/config.h` to adjust:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `kConfThresh` | 0.50 | Detection confidence threshold |
| `kNmsThresh` | 0.45 | NMS IoU threshold |
| `kInputH` | 768 | Model input height |
| `kInputW` | 1312 | Model input width |
| `kNumClass` | 1 | Number of classes (1 = person) |

## Features

- **GPU Postprocessing**: Mask processing, blurring, clipping, and drawing all on GPU
- **Temporal EMA Blending**: Reduces mask flickering in video mode (alpha=0.7)
- **OpenGL Display**: Real-time visualization via CUDA-OpenGL interop
- **Mask-Out Mode**: Blacks out non-person regions for keying applications

## Generate Weights

```bash
python gen_wts.py -w yolo11x-seg.pt -o yolo11x-seg.wts -t seg
```

## INT8 Quantization

1. Prepare calibration images in `build/coco_calib/`
2. Set `USE_INT8` in `include/config.h`
3. Rebuild and serialize
