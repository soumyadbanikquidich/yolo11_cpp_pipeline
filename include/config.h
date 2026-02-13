#pragma once
#define USE_FP16
// #define USE_FP32
// #define USE_INT8

const static char* kInputTensorName = "images";
const static char* kOutputTensorName = "output";
const static char* kProtoTensorName = "proto";
// Number of classes in the model. Set to 1 for person segmentation.
const static int kNumClass = 1;
const static int kBatchSize = 1;
const static int kGpuId = 0;
// Input dimensions
const static int kInputH = 768;
const static int kInputW = 1312;
const static float kNmsThresh = 0.45f;
const static float kConfThresh = 0.50f;
const static int kMaxInputImageSize = 3000 * 3000;
const static int kMaxNumOutputBbox = 1000;
// Quantization input image folder path
const static char* kInputQuantizationFolder = "./coco_calib";
