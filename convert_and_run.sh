#!/bin/bash
# =============================================================================
# YOLO11 Model Conversion Script
# Run this inside the Docker container
# Converts .pt -> .wts -> .engine and runs inference
# =============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=============================================="
echo "YOLO11 Segmentation - Model Conversion & Inference"
echo -e "==============================================${NC}"

# Configuration
PT_MODEL="${1:-/workspace/best_yolo11x_22_12_25.pt}"
MODEL_TYPE="${2:-x}"  # n, s, m, l, x
IMAGES_DIR="${3:-/yolo11/images}"
MODE="${4:-g}"  # g for GPU postprocessing, c for CPU

# Derived paths
MODEL_NAME=$(basename "$PT_MODEL" .pt)
WTS_FILE="/yolo11/${MODEL_NAME}.wts"
ENGINE_FILE="/yolo11/${MODEL_NAME}.engine"

echo ""
echo -e "${YELLOW}Configuration:${NC}"
echo "  PT Model:     $PT_MODEL"
echo "  Model Type:   $MODEL_TYPE"
echo "  WTS File:     $WTS_FILE"
echo "  Engine File:  $ENGINE_FILE"
echo "  Images Dir:   $IMAGES_DIR"
echo "  Postprocess:  $MODE (g=GPU, c=CPU)"
echo ""

# Step 1: Build the code if not already built
if [ ! -f "/yolo11/build/yolo11_seg" ]; then
    echo -e "${YELLOW}>>> Step 1: Building YOLO11 code...${NC}"
    cd /yolo11
    mkdir -p build && cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make -j$(nproc)
    echo -e "${GREEN}Build complete!${NC}"
else
    echo -e "${GREEN}>>> Step 1: yolo11_seg already built, skipping...${NC}"
fi

# Step 2: Convert .pt to .wts
if [ ! -f "$WTS_FILE" ]; then
    echo ""
    echo -e "${YELLOW}>>> Step 2: Converting PT to WTS...${NC}"
    echo "  Input:  $PT_MODEL"
    echo "  Output: $WTS_FILE"
    
    cd /yolo11
    python3 gen_wts.py -w "$PT_MODEL" -o "$WTS_FILE" -t seg
    
    if [ -f "$WTS_FILE" ]; then
        echo -e "${GREEN}WTS file created successfully!${NC}"
        ls -lh "$WTS_FILE"
    else
        echo -e "${RED}Failed to create WTS file!${NC}"
        exit 1
    fi
else
    echo -e "${GREEN}>>> Step 2: WTS file already exists, skipping...${NC}"
    ls -lh "$WTS_FILE"
fi

# Step 3: Convert .wts to .engine
if [ ! -f "$ENGINE_FILE" ]; then
    echo ""
    echo -e "${YELLOW}>>> Step 3: Converting WTS to TensorRT Engine...${NC}"
    echo "  This may take several minutes..."
    
    cd /yolo11/build
    ./yolo11_seg -s "$WTS_FILE" "$ENGINE_FILE" "$MODEL_TYPE"
    
    if [ -f "$ENGINE_FILE" ]; then
        echo -e "${GREEN}Engine file created successfully!${NC}"
        ls -lh "$ENGINE_FILE"
    else
        echo -e "${RED}Failed to create engine file!${NC}"
        exit 1
    fi
else
    echo -e "${GREEN}>>> Step 3: Engine file already exists, skipping...${NC}"
    ls -lh "$ENGINE_FILE"
fi

# Step 4: Run inference
echo ""
echo -e "${YELLOW}>>> Step 4: Running Inference...${NC}"
echo "  Engine:  $ENGINE_FILE"
echo "  Images:  $IMAGES_DIR"
echo "  Mode:    $MODE"

cd /yolo11/build

# Check if images directory exists and has images
if [ ! -d "$IMAGES_DIR" ]; then
    echo -e "${RED}Images directory not found: $IMAGES_DIR${NC}"
    echo "Skipping inference. You can run manually with:"
    echo "  ./yolo11_seg -d $ENGINE_FILE <images_dir> $MODE coco.txt"
else
    IMAGE_COUNT=$(ls -1 "$IMAGES_DIR"/*.{jpg,png,jpeg,JPG,PNG,JPEG} 2>/dev/null | wc -l)
    echo "  Found $IMAGE_COUNT images"
    
    if [ "$IMAGE_COUNT" -gt 0 ]; then
        # Create coco.txt if it doesn't exist (placeholder)
        if [ ! -f "/yolo11/coco.txt" ]; then
            echo "Creating placeholder coco.txt..."
            echo "person" > /yolo11/coco.txt
        fi
        
        ./yolo11_seg -d "$ENGINE_FILE" "$IMAGES_DIR" "$MODE" /yolo11/coco.txt
        
        echo ""
        echo -e "${GREEN}Inference complete!${NC}"
        echo "Output images saved with '_' prefix in the images directory"
    else
        echo -e "${YELLOW}No images found in $IMAGES_DIR${NC}"
        echo "Skipping inference."
    fi
fi

echo ""
echo -e "${GREEN}=============================================="
echo "Done!"
echo -e "==============================================${NC}"
echo ""
echo "Manual inference command:"
echo "  cd /yolo11/build"
echo "  ./yolo11_seg -d $ENGINE_FILE <images_dir> g coco.txt  # GPU postprocessing"
echo "  ./yolo11_seg -d $ENGINE_FILE <images_dir> c coco.txt  # CPU postprocessing"
