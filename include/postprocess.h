#pragma once

#include <opencv2/opencv.hpp>
#include "NvInfer.h"
#include "types.h"

// =============================================================================
// CUDA-related functions for Segmentation GPU Postprocessing
// =============================================================================

// Decode for segmentation (copies bbox + mask coefficients to output buffer)
void cuda_decode_seg(float* predict, int num_bboxes, float confidence_threshold, float* parray, 
                     int max_objects, cudaStream_t stream);

// CUDA NMS
void cuda_nms(float* parray, float nms_threshold, int max_objects, cudaStream_t stream);

// After NMS, compact and gather mask coefficients for kept detections
void cuda_compact_and_gather_masks(float* nms_output, int* final_count_device, float* compacted_masks_out, 
                                   int* mapping_device, int max_objects, cudaStream_t stream);

// Process masks: combine prototypes with mask coefficients using bilinear interpolation
void cuda_process_mask(const float* proto, const float* masks_in, float* masks_out, int num_dets, 
                       int proto_h, int proto_w, int output_h, int output_w, cudaStream_t stream);

// Blur masks using separable box blur to smooth edges
void cuda_blur_masks(float* masks_device, int num_dets, int mask_h, int mask_w, cudaStream_t stream);

// Clip masks to their bounding boxes with soft padding (3% of box size)
void cuda_clip_masks(float* masks, const float* nms_output, const int* mapping_device, int num_dets, 
                     int h, int w, int max_objects, cudaStream_t stream);

// Draw results on image on GPU
void cuda_draw_results(float* image_buffer, const float* final_masks, const float* nms_output,
                       const int* mask_mapping, int num_dets, int mask_mode, float mask_thresh, 
                       int w, int h, int max_objects, cudaStream_t stream);

// Temporal EMA blending to reduce flickering in video mode
void cuda_temporal_blend(float* current, float* previous, float alpha, int total_elements, cudaStream_t stream);

// =============================================================================
// CPU Drawing functions (legacy, for image mode)
// =============================================================================
cv::Rect get_rect(cv::Mat& img, float bbox[4]);

void nms(std::vector<Detection>& res, float* output, float conf_thresh, float nms_thresh = 0.5);

void draw_mask_bbox(cv::Mat& img, std::vector<Detection>& dets, std::vector<cv::Mat>& masks,
                    std::unordered_map<int, std::string>& labels_map);
