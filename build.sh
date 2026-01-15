#!/bin/bash
# =============================================================================
# YOLO11 Segmentation - Build Script
# Run this inside the Docker container after running ./run.sh
# =============================================================================

set -e  # Exit on error

echo "=============================================="
echo "Building YOLO11 Segmentation with GPU Postprocessing"
echo "=============================================="

cd /yolo11

# Create build directory if it doesn't exist
if [ ! -d "build" ]; then
    mkdir build
fi

cd build

# Configure with CMake
echo ""
echo ">>> Configuring with CMake..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda

# Build
echo ""
echo ">>> Building..."
make -j$(nproc)

echo ""
echo "=============================================="
echo "Build Complete!"
echo "=============================================="
echo ""
echo "Available executables in /yolo11/build:"
ls -la *.exe 2>/dev/null || ls -la yolo11_* 2>/dev/null || echo "  (check for yolo11_seg binary)"
echo ""
echo "Usage examples:"
echo "  # Serialize model to TensorRT engine:"
echo "  ./yolo11_seg -s ../yolo11m-seg.wts ../yolo11m-seg.engine m"
echo ""
echo "  # Run inference with GPU postprocessing:"
echo "  ./yolo11_seg -d ../yolo11m-seg.engine ../images g coco.txt"
echo ""
echo "  # Run inference with CPU postprocessing:"
echo "  ./yolo11_seg -d ../yolo11m-seg.engine ../images c coco.txt"
