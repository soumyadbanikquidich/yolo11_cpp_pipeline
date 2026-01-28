#!/bin/bash
# Verify Yolo11 Segmentation Deployment in Docker

echo "Cleaning build directory (using docker)..."
docker run --rm -v $(pwd):/yolo11 stiqy_v2:latest rm -rf /yolo11/build

echo "Running Verification in Docker..."

docker run --rm --gpus=all \
    --net=host \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -e DISPLAY=$DISPLAY \
    -v $(pwd):/yolo11 \
    -v /home/soumyadeep@quidich.local/soumyadeep/auto-labeler:/videodata \
    -w /yolo11 \
    stiqy_v2:latest \
    bash -c "
        mkdir -p build && cd build
        echo 'Build Start'
        cmake .. || exit 1
        make yolo11_seg -j\$(nproc) || exit 1
        echo 'Build Success. Running Inference...'
        export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:/usr/local/cuda/lib64
        ./yolo11_seg -v ../best_yolo11x_22_12_25.engine /videodata/AI_Keyer4_Recording.MOV
    "
