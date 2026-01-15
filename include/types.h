#pragma once
#include "config.h"

struct alignas(float) Detection {
    //center_x center_y w h
    float bbox[4];
    float conf;  // bbox_conf * cls_conf
    float class_id;
    float mask[32];
    float keypoints[kNumberOfPoints * 3];  // 17*3 keypoints
    float angle;                           // obb angle
};

struct AffineMatrix {
    float value[6];
};

// bbox_element for segmentation GPU postprocessing:
// left, top, right, bottom, confidence, class_id, keepflag = 7 floats
// + mask[32] coefficients = 32 floats
// Total: 39 floats
const int bbox_element = 7 + 32;
