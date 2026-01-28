#pragma once
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

// Upload a device linear RGBA8 uchar4 buffer (devPtr with pitchBytes) to a registered GL texture
// cudaRes must be a cudaGraphicsResource_t previously created with cudaGraphicsGLRegisterImage.
// The function maps the resource, copies device->array asynchronously on the provided stream, and unmaps.
// Returns cuda success code.
cudaError_t uploadDeviceRGBAtoGLTexture(cudaStream_t stream, cudaGraphicsResource_t cudaRes,
                                        const void* devPtr, size_t pitchBytes,
                                        int width, int height);
