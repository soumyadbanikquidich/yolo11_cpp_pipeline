#pragma once

#include <cuda_runtime.h>

// Convert planar float RGB (3 * W * H floats) in device memory to packed RGBA8 (uchar4) in device memory.
// src_planar: pointer to device float buffer (R plane, then G plane, then B plane), values expected in [0..255]
// dst_rgba: pointer to device uchar4 buffer with at least W*H elements (contiguous)
// width/height in pixels
// stream: CUDA stream to launch on
void convertPlanarFloatToRGBAAsync(const float* src_planar, unsigned char* dst_rgba, int width, int height, cudaStream_t stream);
