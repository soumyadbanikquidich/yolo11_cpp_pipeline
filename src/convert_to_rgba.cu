// Convert planar float RGB to packed RGBA8 (unsigned char per channel)
#include "convert_to_rgba.h"
#include <cuda_runtime.h>

__global__ void planar_to_rgba_kernel(const float* src, unsigned char* dst, int width, int height) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= width || y >= height) return;
	int idx = y * width + x;
	const float* r_plane = src;
	const float* g_plane = src + width * height;
	const float* b_plane = src + 2 * width * height;
	float rf = r_plane[idx];
	float gf = g_plane[idx];
	float bf = b_plane[idx];
	// Expectation: preprocess writes normalized floats in [0,1]. Convert to 0..255 range.
	unsigned char r = static_cast<unsigned char>(fminf(255.0f, fmaxf(0.0f, rf * 255.0f)));
	unsigned char g = static_cast<unsigned char>(fminf(255.0f, fmaxf(0.0f, gf * 255.0f)));
	unsigned char b = static_cast<unsigned char>(fminf(255.0f, fmaxf(0.0f, bf * 255.0f)));
	int out = (y * width + x) * 4;
	dst[out + 0] = r;
	dst[out + 1] = g;
	dst[out + 2] = b;
	dst[out + 3] = 255;
}

void convertPlanarFloatToRGBAAsync(const float* src_planar, unsigned char* dst_rgba, int width, int height, cudaStream_t stream) {
	dim3 block(16, 16);
	dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
	planar_to_rgba_kernel<<<grid, block, 0, stream>>>(src_planar, dst_rgba, width, height);
}

