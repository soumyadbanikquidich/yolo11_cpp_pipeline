__global__ void draw_results_on_image_kernel(
    float* image_buffer,      // The preprocessed RRRGGGBBB image buffer
    const float* final_masks, // The final, high-quality masks from process_mask_kernel (compacted order)
    const float* nms_output,  // The buffer with all detection info (decode_ptr_device)
    const int* mask_mapping,  // device mapping: nms slot -> compacted mask index (-1 if none)
    int num_dets,
    int mask_mode,
    float mask_thresh) {

    // 2D grid: one thread per pixel
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= kInputW || y >= kInputH) {
        return;
    }

    // This thread is responsible for one pixel (x,y).
    // We check if this pixel is covered by ANY of the valid masks.
    bool pixel_is_covered = false;
    for (int i = 0; i < kMaxNumOutputBbox; ++i) {
        const float* pcurrent = nms_output + 1 + i * bbox_element;
        // Check if this slot contains a valid detection that was kept by NMS
        if ((int)pcurrent[6] == 1) { 
            
            // ====================================================================
            // === THE "SOFT CLIP" LOGIC                                        ===
            // ====================================================================
            float left   = pcurrent[0];
            float top    = pcurrent[1];
            float right  = pcurrent[2];
            float bottom = pcurrent[3];

            // 1. Calculate an adaptive padding based on the box size.
            //    Padding is 15% of the largest dimension of the box.
            float box_w = right - left;
            float box_h = bottom - top;
            float padding = 0.03f * fmaxf(box_w, box_h);

            // 2. Define the expanded, "soft" bounding box.
            float padded_left   = left - padding;
            float padded_top    = top - padding;
            float padded_right  = right + padding;
            float padded_bottom = bottom + padding;

            // 3. Check if our current pixel (x,y) is inside this padded box.
            //    If it's not, we don't even need to check the mask value.
            if (x >= padded_left && x < padded_right && y >= padded_top && y < padded_bottom) {
                
                int compacted_mask_index = mask_mapping[i];
                if (compacted_mask_index >= 0 && compacted_mask_index < num_dets) {
                    
                    // 4. Only if inside the soft box, we check the actual mask probability.
                    float mask_val = final_masks[compacted_mask_index * (kInputW * kInputH) + y * kInputW + x];
                    if (mask_val > mask_thresh) {
                        pixel_is_covered = true;
                        break; // Found a mask for this pixel, we are done.
                    }
                }
            }
        }
    }

    // The rest of the kernel logic remains the same
    if (mask_mode == 1) { // "Mask-Out" mode
        if (!pixel_is_covered) {
            int area = kInputW * kInputH;
            image_buffer[y * kInputW + x] = 0.0f; // R
            image_buffer[area + y * kInputW + x] = 0.0f; // G
            image_buffer[2 * area + y * kInputW + x] = 0.0f; // B
        }
    } else { // "White Mask" mode
        if (pixel_is_covered) {
            int area = kInputW * kInputH;
            float* r_ptr = image_buffer + y * kInputW + x;
            float* g_ptr = r_ptr + area;
            float* b_ptr = g_ptr + area;
            *r_ptr = *r_ptr * 0.5f + 1.0f * 0.5f; // Blend with normalized white
            *g_ptr = *g_ptr * 0.5f + 1.0f * 0.5f;
            *b_ptr = *b_ptr * 0.5f + 1.0f * 0.5f;
        }
    }
}



// Host wrapper function
void cuda_draw_results(float* image_buffer, const float* final_masks, const float* nms_output,
                       const int* mask_mapping, int num_dets, int mask_mode, float mask_thresh, cudaStream_t stream) {
    if (num_dets == 0) return;

    dim3 block_dim(16, 16);
    dim3 grid_dim((kInputW + block_dim.x - 1) / block_dim.x, (kInputH + block_dim.y - 1) / block_dim.y);
    
    auto start = std::chrono::high_resolution_clock::now();
    draw_results_on_image_kernel<<<grid_dim, block_dim, 0, stream>>>(
        image_buffer, final_masks, nms_output, mask_mapping, num_dets, mask_mode, mask_thresh);
    cudaStreamSynchronize(stream); // Ensure kernel completion before timing
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    std::cout << "    [GPU Timer] 7. Drawing results on image: " << duration.count() << " ms" << std::endl;
}

// ROI-aware kernel wrapper: only process pixels inside the given ROI rectangle
__global__ void draw_results_on_image_kernel_roi(
    float* image_buffer,
    const float* final_masks,
    const float* nms_output,
    const int* mask_mapping,
    int num_dets,
    int mask_mode,
    float mask_thresh,
    int roi_x, int roi_y, int roi_w, int roi_h) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= kInputW || y >= kInputH) return;

    // Early skip if outside ROI
    if (x < roi_x || x >= (roi_x + roi_w) || y < roi_y || y >= (roi_y + roi_h)) return;

    // The rest of the logic is identical to draw_results_on_image_kernel
    bool pixel_is_covered = false;
    for (int i = 0; i < kMaxNumOutputBbox; ++i) {
        const float* pcurrent = nms_output + 1 + i * bbox_element;
        if ((int)pcurrent[6] == 1) {
            float left   = pcurrent[0];
            float top    = pcurrent[1];
            float right  = pcurrent[2];
            float bottom = pcurrent[3];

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
                    float mask_val = final_masks[compacted_mask_index * (kInputW * kInputH) + y * kInputW + x];
                    if (mask_val > mask_thresh) {
                        pixel_is_covered = true;
                        break;
                    }
                }
            }
        }
    }

    if (mask_mode == 1) {
        if (!pixel_is_covered) {
            int area = kInputW * kInputH;
            image_buffer[y * kInputW + x] = 0.0f;
            image_buffer[area + y * kInputW + x] = 0.0f;
            image_buffer[2 * area + y * kInputW + x] = 0.0f;
        }
    } else {
        if (pixel_is_covered) {
            int area = kInputW * kInputH;
            float* r_ptr = image_buffer + y * kInputW + x;
            float* g_ptr = r_ptr + area;
            float* b_ptr = g_ptr + area;
            *r_ptr = *r_ptr * 0.5f + 255.0f * 0.5f;
            *g_ptr = *g_ptr * 0.5f + 255.0f * 0.5f;
            *b_ptr = *b_ptr * 0.5f + 255.0f * 0.5f;
        }
    }
}

void cuda_draw_results_roi(float* image_buffer, const float* final_masks, const float* nms_output,
                           const int* mask_mapping, int num_dets, int mask_mode, float mask_thresh,
                           int roi_x, int roi_y, int roi_w, int roi_h, cudaStream_t stream) {
    if (num_dets == 0) return;
    dim3 block_dim(16, 16);
    dim3 grid_dim((kInputW + block_dim.x - 1) / block_dim.x, (kInputH + block_dim.y - 1) / block_dim.y);

    auto start = std::chrono::high_resolution_clock::now();
    draw_results_on_image_kernel_roi<<<grid_dim, block_dim, 0, stream>>>(
        image_buffer, final_masks, nms_output, mask_mapping, num_dets, mask_mode, mask_thresh, roi_x, roi_y, roi_w, roi_h);
    cudaStreamSynchronize(stream);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    std::cout << "    [GPU Timer] 7. Drawing results on image (ROI): " << duration.count() << " ms" << std::endl;
