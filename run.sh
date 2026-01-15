#!/bin/bash
# =============================================================================
# YOLO11 Segmentation - Docker Run Script
# Uses the same stiqy_v2:latest container as YOLOv8
# =============================================================================

cd "$( cd "$( dirname "$0" )" && pwd )"
# xhost +

CONTAINER_NAME=yolo11_container

# Stop and remove the container if it exists
if [ "$(docker ps -q -f name=$CONTAINER_NAME)" ]; then
    docker rm -f $CONTAINER_NAME
fi

# Get the parent directory (StiQy_sgementation) for mounting shared resources
PARENT_DIR=$(dirname "$PWD")

docker run -it --rm --gpus=all \
    --name=$CONTAINER_NAME \
    --net=host \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -e DISPLAY=$DISPLAY \
    -v $PWD:/yolo11 \
    -v $PARENT_DIR:/workspace \
    -v $PARENT_DIR/StiQy_2.0/external/Decklink-SDK/include:/opt/blackmagic/include \
    --privileged \
    -e PYTHONIOENCODING=utf8 \
    -v /home/soumyadeep@quidich.local/Downloads/CAM1_frames:/yolo11/images \
    -v /home/soumyadeep@quidich.local/soumyadeep/StiQy_sgementation/AI_Keyer4_Recording.MOV:/yolo11/input.mp4 \
    -v /home/soumyadeep@quidich.local/soumyadeep/StiQy_sgementation/trt_model_outputs:/yolo11/outputs \
    stiqy_v2:latest /bin/bash
