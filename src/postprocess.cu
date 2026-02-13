//
// Created by lindsay on 23-7-17.
// Extended with full GPU segmentation postprocessing for YOLO11
// Following the same pattern as YOLOv8 GPU postprocessing
//
#include "postprocess.h"
#include "config.h"
#include "types.h"
#include "cuda_utils.h"
#include <chrono>

// =============================================================================
// YOLO11 SEGMENTATION GPU POSTPROCESSING KERNELS
// Adapted from YOLOv8 implementation - same architecture, same mask format
// =============================================================================

// Detection stride for YOLO11 segmentation model output
// 4 bbox + 1 conf + 1 class_id + 32 mask + 51 keypoints + 1 angle = 90 floats
#define DETECTION_SIZE_SEG 90

// =============================================================================
// DECODE KERNEL FOR SEGMENTATION (copies mask coefficients)
// =============================================================================
static __global__ void decode_kernel_seg(float* predict, int num_bboxes_placeholder, 
                                         float confidence_threshold, float* parray,
                                         int max_objects) {
    // The first float of the `predict` buffer is the number of valid detections.
    int count = (int)predict[0];
    
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    if (position >= count) {
        return;
    }

    // Pointer to the start of the current detection's data
    float* pitem = predict + 1 + position * DETECTION_SIZE_SEG;

    float confidence = pitem[4];
    if (confidence < confidence_threshold) {
        return;
    }

    // This detection is valid, add it to our intermediate buffer
    int index = atomicAdd(parray, 1);
    if (index >= max_objects) {
        return;
    }

    float* pout_item = parray + 1 + index * bbox_element;

    // Bbox is already in xyxy format in this layout
    *pout_item++ = pitem[0]; // left
    *pout_item++ = pitem[1]; // top
    *pout_item++ = pitem[2]; // right
    *pout_item++ = pitem[3]; // bottom
    *pout_item++ = pitem[4]; // confidence
    *pout_item++ = pitem[5]; // class_id
    *pout_item++ = 1;        // 1 = keep, 0 = ignore

    // Copy the 32 mask coefficients, which start at index 6
    float* mask_coeffs_ptr = pitem + 6;
    for (int i = 0; i < 32; ++i) {
        *pout_item++ = mask_coeffs_ptr[i];
    }
}

// =============================================================================
// COMPACT AND GATHER MASKS KERNEL
// =============================================================================
static __global__ void compact_and_gather_masks_kernel(float* nms_output, int* final_count, 
                                                       float* compacted_masks_out, 
                                                       int* mapping_out, int max_objects) {
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    if (position >= max_objects) {
        return;
    }

    // The number of items to check is stored at nms_output[0]
    int count = (int)nms_output[0];
    if (position >= count) {
        return;
    }

    float* pcurrent = nms_output + 1 + position * bbox_element;
    int keep_flag = (int)pcurrent[6];

    if (keep_flag == 1) {
        // This detection was kept by NMS. Get its new, compacted index.
        int final_index = atomicAdd(final_count, 1);
        
        // The mask coefficients start at index 7 in our nms_output layout.
        float* mask_src = pcurrent + 7;
        float* mask_dst = compacted_masks_out + final_index * 32;

        for (int i = 0; i < 32; ++i) {
            mask_dst[i] = mask_src[i];
        }
        // record mapping from nms slot -> final compacted index
        mapping_out[position] = final_index;
    }
}

// =============================================================================
// MASK PROCESSING KERNEL (with bilinear interpolation)
// =============================================================================
__global__ void process_mask_kernel(const float* proto, const float* masks_in, float* masks_out, 
                                    int num_dets, int proto_h, int proto_w, int output_h, int output_w) {
    // Parallelize over every output pixel and every detection
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int det_idx = blockIdx.z * blockDim.z + threadIdx.z;

    // Check bounds
    if (x >= output_w || y >= output_h || det_idx >= num_dets) {
        return;
    }

    // --- Start of Bilinear Interpolation ---
    // Calculate the coordinate in the prototype buffer as a float
    // Use pixel-center mapping: proto = (x + 0.5)/scale - 0.5
    float scale = (float)output_w / (float)proto_w;
    float proto_x_float = ((float)x + 0.5f) / scale - 0.5f;
    float proto_y_float = ((float)y + 0.5f) / scale - 0.5f;

    // Get the integer coordinates of the top-left prototype pixel
    int proto_x1 = (int)floorf(proto_x_float);
    int proto_y1 = (int)floorf(proto_y_float);
    
    // Get the integer coordinates of the bottom-right prototype pixel
    int proto_x2 = proto_x1 + 1;
    int proto_y2 = proto_y1 + 1;

    // Calculate the interpolation weights
    float w_x = proto_x_float - proto_x1;
    float w_y = proto_y_float - proto_y1;

    // --- End of Bilinear Interpolation Setup ---

    const float* mask_weights = masks_in + det_idx * 32;
    float mask_val = 0.0f;

    // Perform the dot product 32 times, but for each coefficient,
    // we interpolate the prototype value first.
    for (int j = 0; j < 32; ++j) {
        const float* proto_channel = proto + j * (proto_h * proto_w);

        // Get the values of the four surrounding prototype pixels, with boundary checks
        float p1 = (proto_x1 >= 0 && proto_y1 >= 0) ? proto_channel[proto_y1 * proto_w + proto_x1] : 0.0f;
        float p2 = (proto_x2 < proto_w && proto_y1 >= 0) ? proto_channel[proto_y1 * proto_w + proto_x2] : 0.0f;
        float p3 = (proto_x1 >= 0 && proto_y2 < proto_h) ? proto_channel[proto_y2 * proto_w + proto_x1] : 0.0f;
        float p4 = (proto_x2 < proto_w && proto_y2 < proto_h) ? proto_channel[proto_y2 * proto_w + proto_x2] : 0.0f;

        // Perform the bilinear interpolation for this channel
        float interpolated_p = p1 * (1 - w_x) * (1 - w_y) + p2 * w_x * (1 - w_y) + 
                               p3 * (1 - w_x) * w_y + p4 * w_x * w_y;
        
        mask_val += mask_weights[j] * interpolated_p;
    }

    float sigmoid_val = 1.0f / (1.0f + expf(-mask_val));

    masks_out[det_idx * (output_h * output_w) + y * output_w + x] = sigmoid_val;
}

// =============================================================================
// BOX BLUR KERNELS (separable, multi-mask)
// =============================================================================
__global__ void box_blur_horizontal(const float* src, float* dst, int w, int h, int num_masks) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int m = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= w || y >= h || m >= num_masks) return;
    int r = 1; // radius
    float sum = 0.0f;
    int count = 0;
    int base = m * w * h + y * w;
    for (int dx = -r; dx <= r; ++dx) {
        int nx = x + dx;
        if (nx >= 0 && nx < w) {
            sum += src[base + nx];
            count++;
        }
    }
    dst[base + x] = sum / count;
}

__global__ void box_blur_vertical(const float* src, float* dst, int w, int h, int num_masks) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int m = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= w || y >= h || m >= num_masks) return;
    int r = 1;
    float sum = 0.0f;
    int count = 0;
    int base = m * w * h;
    for (int dy = -r; dy <= r; ++dy) {
        int ny = y + dy;
        if (ny >= 0 && ny < h) {
            sum += src[base + ny * w + x];
            count++;
        }
    }
    dst[base + y * w + x] = sum / count;
}

// =============================================================================
// CLIP MASKS TO BBOX KERNEL (with soft padding)
// =============================================================================
__global__ void clip_masks_kernel(float* masks, const float* nms_output, const int* mapping, 
                                  int num_dets, int h, int w, int max_objects) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int det_idx = blockIdx.z; // Compacted mask index

    if (x >= w || y >= h || det_idx >= num_dets) return;

    // Find the original NMS slot that corresponds to this mask
    int nms_slot = -1;
    for (int i = 0; i < max_objects; ++i) {
        if (mapping[i] == det_idx) {
            nms_slot = i;
            break;
        }
    }
    
    if (nms_slot == -1) return;

    // Get the bounding box for this detection
    const float* pcurrent = nms_output + 1 + nms_slot * bbox_element;
    float left   = pcurrent[0];
    float top    = pcurrent[1];
    float right  = pcurrent[2];
    float bottom = pcurrent[3];

    // Soft clip: use adaptive padding (3% of box size)
    float box_w = right - left;
    float box_h = bottom - top;
    float padding = 0.03f * fmaxf(box_w, box_h);

    float padded_left   = left - padding;
    float padded_top    = top - padding;
    float padded_right  = right + padding;
    float padded_bottom = bottom + padding;

    // If outside the padded bounding box, set mask to 0
    if (x < padded_left || x >= padded_right || y < padded_top || y >= padded_bottom) {
        masks[det_idx * h * w + y * w + x] = 0.0f;
    }
}

// =============================================================================
// EXISTING DETECTION KERNELS (OBB and standard detection - unchanged)
// =============================================================================
static __global__ void decode_kernel_obb(float* predict, int num_bboxes, float confidence_threshold, float* parray,
                                         int max_objects) {
    float count = predict[0];
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    if (position >= count)
        return;

    float* pitem = predict + 1 + position * (sizeof(Detection) / sizeof(float));
    int index = atomicAdd(parray, 1);
    if (index >= max_objects)
        return;

    float confidence = pitem[4];

    if (confidence < confidence_threshold)
        return;
    //[center_x center_y w h conf class_id  mask[32] keypoints[51] angle]
    float cx = pitem[0];
    float cy = pitem[1];
    float width = pitem[2];
    float height = pitem[3];
    float label = pitem[5];
    float angle = pitem[89];

    float* pout_item = parray + 1 + index * bbox_element;
    *pout_item++ = cx;
    *pout_item++ = cy;
    *pout_item++ = width;
    *pout_item++ = height;
    *pout_item++ = confidence;
    *pout_item++ = label;
    *pout_item++ = 1;  // 1 = keep, 0 = ignore
    *pout_item++ = angle;
}

static __global__ void decode_kernel(float* predict, int num_bboxes, float confidence_threshold, float* parray,
                                     int max_objects) {
    float count = predict[0];
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    if (position >= count)
        return;

    float* pitem = predict + 1 + position * (sizeof(Detection) / sizeof(float));
    int index = atomicAdd(parray, 1);
    if (index >= max_objects)
        return;

    float confidence = pitem[4];
    if (confidence < confidence_threshold)
        return;

    float left = pitem[0];
    float top = pitem[1];
    float right = pitem[2];
    float bottom = pitem[3];
    float label = pitem[5];

    float* pout_item = parray + 1 + index * bbox_element;
    *pout_item++ = left;
    *pout_item++ = top;
    *pout_item++ = right;
    *pout_item++ = bottom;
    *pout_item++ = confidence;
    *pout_item++ = label;
    *pout_item++ = 1;  // 1 = keep, 0 = ignore
}

static __device__ float box_iou(float aleft, float atop, float aright, float abottom, float bleft, float btop,
                                float bright, float bbottom) {
    float cleft = max(aleft, bleft);
    float ctop = max(atop, btop);
    float cright = min(aright, bright);
    float cbottom = min(abottom, bbottom);
    float c_area = max(cright - cleft, 0.0f) * max(cbottom - ctop, 0.0f);
    if (c_area == 0.0f)
        return 0.0f;

    float a_area = max(0.0f, aright - aleft) * max(0.0f, abottom - atop);
    float b_area = max(0.0f, bright - bleft) * max(0.0f, bbottom - btop);
    return c_area / (a_area + b_area - c_area);
}

static __global__ void nms_kernel(float* bboxes, int max_objects, float threshold) {
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    int count = min(static_cast<int>(bboxes[0]), max_objects);
    if (position >= count)
        return;

    float* pcurrent = bboxes + 1 + position * bbox_element;
    for (int i = 0; i < count; ++i) {
        float* pitem = bboxes + 1 + i * bbox_element;
        if (i == position || pcurrent[5] != pitem[5])
            continue;
        if (pitem[4] >= pcurrent[4]) {
            if (pitem[4] == pcurrent[4] && i < position)
                continue;
            float iou =
                    box_iou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], pitem[0], pitem[1], pitem[2], pitem[3]);
            if (iou > threshold) {
                pcurrent[6] = 0;
                return;
            }
        }
    }
}

static __device__ void convariance_matrix(float w, float h, float r, float& a, float& b, float& c) {
    float a_val = w * w / 12.0f;
    float b_val = h * h / 12.0f;
    float cos_r = cosf(r);
    float sin_r = sinf(r);

    a = a_val * cos_r * cos_r + b_val * sin_r * sin_r;
    b = a_val * sin_r * sin_r + b_val * cos_r * cos_r;
    c = (a_val - b_val) * sin_r * cos_r;
}

static __device__ float box_probiou(float cx1, float cy1, float w1, float h1, float r1, float cx2, float cy2, float w2,
                                    float h2, float r2, float eps = 1e-7) {

    // Calculate the prob iou between oriented bounding boxes, https://arxiv.org/pdf/2106.06072v1.pdf.
    float a1, b1, c1, a2, b2, c2;
    convariance_matrix(w1, h1, r1, a1, b1, c1);
    convariance_matrix(w2, h2, r2, a2, b2, c2);

    float t1 = ((a1 + a2) * powf(cy1 - cy2, 2) + (b1 + b2) * powf(cx1 - cx2, 2)) /
               ((a1 + a2) * (b1 + b2) - powf(c1 + c2, 2) + eps);
    float t2 = ((c1 + c2) * (cx2 - cx1) * (cy1 - cy2)) / ((a1 + a2) * (b1 + b2) - powf(c1 + c2, 2) + eps);
    float t3 = logf(((a1 + a2) * (b1 + b2) - powf(c1 + c2, 2)) /
                            (4 * sqrtf(fmaxf(a1 * b1 - c1 * c1, 0.0f)) * sqrtf(fmaxf(a2 * b2 - c2 * c2, 0.0f)) + eps) +
                    eps);
    float bd = 0.25f * t1 + 0.5f * t2 + 0.5f * t3;
    bd = fmaxf(fminf(bd, 100.0f), eps);
    float hd = sqrtf(1.0f - expf(-bd) + eps);
    return 1 - hd;
}

static __global__ void nms_kernel_obb(float* bboxes, int max_objects, float threshold) {
    int position = (blockDim.x * blockIdx.x + threadIdx.x);
    int count = min(static_cast<int>(bboxes[0]), max_objects);
    if (position >= count)
        return;

    float* pcurrent = bboxes + 1 + position * bbox_element;
    for (int i = 0; i < count; ++i) {
        float* pitem = bboxes + 1 + i * bbox_element;
        if (i == position || pcurrent[5] != pitem[5])
            continue;
        if (pitem[4] >= pcurrent[4]) {
            if (pitem[4] == pcurrent[4] && i < position)
                continue;
            float iou = box_probiou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], pcurrent[7], pitem[0], pitem[1],
                                    pitem[2], pitem[3], pitem[7]);
            if (iou > threshold) {
                pcurrent[6] = 0;
                return;
            }
        }
    }
}

// =============================================================================
// HOST WRAPPER FUNCTIONS
// =============================================================================

// Decode for segmentation (copies mask coefficients)
void cuda_decode_seg(float* predict, int num_bboxes, float confidence_threshold, float* parray, 
                     int max_objects, cudaStream_t stream) {
    int block = 256;
    int grid = ceil(num_bboxes / (float)block);
    decode_kernel_seg<<<grid, block, 0, stream>>>((float*)predict, num_bboxes, confidence_threshold, 
                                                   parray, max_objects);
}

// Standard decode (doesn't copy mask coefficients - for detection only)
void cuda_decode(float* predict, int num_bboxes, float confidence_threshold, float* parray, int max_objects,
                 cudaStream_t stream) {
    int block = 256;
    int grid = ceil(num_bboxes / (float)block);
    decode_kernel<<<grid, block, 0, stream>>>((float*)predict, num_bboxes, confidence_threshold, parray, max_objects);
}

void cuda_nms(float* parray, float nms_threshold, int max_objects, cudaStream_t stream) {
    int block = max_objects < 256 ? max_objects : 256;
    int grid = ceil(max_objects / (float)block);
    nms_kernel<<<grid, block, 0, stream>>>(parray, max_objects, nms_threshold);
}

void cuda_decode_obb(float* predict, int num_bboxes, float confidence_threshold, float* parray, int max_objects,
                     cudaStream_t stream) {
    int block = 256;
    int grid = ceil(num_bboxes / (float)block);
    decode_kernel_obb<<<grid, block, 0, stream>>>((float*)predict, num_bboxes, confidence_threshold, parray,
                                                  max_objects);
}

void cuda_nms_obb(float* parray, float nms_threshold, int max_objects, cudaStream_t stream) {
    int block = max_objects < 256 ? max_objects : 256;
    int grid = ceil(max_objects / (float)block);
    nms_kernel_obb<<<grid, block, 0, stream>>>(parray, max_objects, nms_threshold);
}

// Compact and gather mask coefficients after NMS
void cuda_compact_and_gather_masks(float* nms_output, int* final_count_device, float* compacted_masks_out, 
                                   int* mapping_device, int max_objects, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(final_count_device, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(mapping_device, -1, sizeof(int) * max_objects, stream));
    int threads = 256;
    int blocks = (max_objects + threads - 1) / threads;
    compact_and_gather_masks_kernel<<<blocks, threads, 0, stream>>>(nms_output, final_count_device, 
                                                                    compacted_masks_out, mapping_device, max_objects);
}

// Process masks: combine prototypes with mask coefficients
void cuda_process_mask(const float* proto, const float* masks_in, float* masks_out, int num_dets, 
                       int proto_h, int proto_w, int output_h, int output_w, cudaStream_t stream) {
    if (num_dets == 0) return;

    // Define the 3D grid dimensions
    dim3 block_dim(16, 16, 1);
    
    dim3 grid_dim(
        (output_w + block_dim.x - 1) / block_dim.x,
        (output_h + block_dim.y - 1) / block_dim.y,
        (num_dets + block_dim.z - 1) / block_dim.z
    );
    
    process_mask_kernel<<<grid_dim, block_dim, 0, stream>>>(proto, masks_in, masks_out, num_dets, 
                                                            proto_h, proto_w, output_h, output_w);
}

// Blur masks using separable box blur
void cuda_blur_masks(float* masks_device, int num_dets, int mask_h, int mask_w, cudaStream_t stream) {
    if (num_dets <= 0) return;
    size_t per = (size_t)mask_h * mask_w;
    float* tmp = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&tmp, sizeof(float) * per * num_dets));
    dim3 block(16, 16, 1);
    dim3 grid((mask_w + block.x - 1) / block.x, (mask_h + block.y - 1) / block.y, 
              (num_dets + block.z - 1) / block.z);

    // horizontal pass: read from masks_device, write to tmp
    box_blur_horizontal<<<grid, block, 0, stream>>>(masks_device, tmp, mask_w, mask_h, num_dets);
    // vertical pass: read from tmp, write back to masks_device
    box_blur_vertical<<<grid, block, 0, stream>>>(tmp, masks_device, mask_w, mask_h, num_dets);

    CUDA_CHECK(cudaFree(tmp));
}

// Clip masks to their bounding boxes with soft padding
void cuda_clip_masks(float* masks, const float* nms_output, const int* mapping_device, int num_dets, 
                     int h, int w, int max_objects, cudaStream_t stream) {
    if (num_dets == 0) return;
    dim3 block(16, 16, 1);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y, num_dets);
    clip_masks_kernel<<<grid, block, 0, stream>>>(masks, nms_output, mapping_device, num_dets, h, w, max_objects);
}

// =============================================================================
// DRAW RESULTS KERNELS (Visualization)
// =============================================================================

__global__ void draw_results_on_image_kernel(
    float* image_buffer,
    const float* final_masks,
    const float* nms_output,
    const int* mask_mapping,
    int num_dets,
    int mask_mode,
    float mask_thresh,
    int w, int h, int max_objects) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) {
        return;
    }

    bool pixel_is_covered = false;
    for (int i = 0; i < max_objects; ++i) {
        const float* pcurrent = nms_output + 1 + i * bbox_element;
        // Check if this slot contains a valid detection that was kept by NMS
        if ((int)pcurrent[6] == 1) { 
            float left   = pcurrent[0];
            float top    = pcurrent[1];
            float right  = pcurrent[2];
            float bottom = pcurrent[3];

            // Adaptive padding based on box size
            float box_w = right - left;
            float box_h = bottom - top;
            float padding = 0.03f * fmaxf(box_w, box_h);

            float padded_left   = left - padding;
            float padded_top    = top - padding;
            float padded_right  = right + padding;
            float padded_bottom = bottom + padding;

            if (x >= padded_left && x < padded_right && y >= padded_top && y < padded_bottom) {
                int compacted_mask_index = mask_mapping[i];
                if (compacted_mask_index >= 0 && compacted_mask_index < num_dets) {
                    float mask_val = final_masks[compacted_mask_index * (w * h) + y * w + x];
                    if (mask_val > mask_thresh) {
                        pixel_is_covered = true;
                        break;
                    }
                }
            }
        }
    }

    if (mask_mode == 1) { // Mask-Out
        if (!pixel_is_covered) {
            int area = w * h;
            image_buffer[y * w + x] = 0.0f;
            image_buffer[area + y * w + x] = 0.0f;
            image_buffer[2 * area + y * w + x] = 0.0f;
        }
    } else { // White Overlay
        if (pixel_is_covered) {
            int area = w * h;
            float* r_ptr = image_buffer + y * w + x;
            float* g_ptr = r_ptr + area;
            float* b_ptr = g_ptr + area;
            *r_ptr = *r_ptr * 0.5f + 1.0f * 0.5f;
            *g_ptr = *g_ptr * 0.5f + 1.0f * 0.5f;
            *b_ptr = *b_ptr * 0.5f + 1.0f * 0.5f;
        }
    }
}

void cuda_draw_results(float* image_buffer, const float* final_masks, const float* nms_output,
                       const int* mask_mapping, int num_dets, int mask_mode, float mask_thresh, 
                       int w, int h, int max_objects, cudaStream_t stream) {
    if (num_dets <= 0 && mask_mode != 1) return;

    dim3 block_dim(16, 16);
    dim3 grid_dim((w + block_dim.x - 1) / block_dim.x, (h + block_dim.y - 1) / block_dim.y);
    
    draw_results_on_image_kernel<<<grid_dim, block_dim, 0, stream>>>(
        image_buffer, final_masks, nms_output, mask_mapping, num_dets, mask_mode, mask_thresh, w, h, max_objects);
}

// =============================================================================
// TEMPORAL EMA BLENDING (Anti-Flicker)
// =============================================================================

__global__ void temporal_blend_kernel(float* current, float* previous, float alpha, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;
    
    float blended = alpha * current[idx] + (1.0f - alpha) * previous[idx];
    current[idx] = blended;
    previous[idx] = blended;
}

void cuda_temporal_blend(float* current, float* previous, float alpha, int total_elements, cudaStream_t stream) {
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;
    temporal_blend_kernel<<<blocks, threads, 0, stream>>>(current, previous, alpha, total_elements);
}

