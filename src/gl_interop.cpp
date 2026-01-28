#include "gl_interop.h"
#include <iostream>

cudaError_t uploadDeviceRGBAtoGLTexture(cudaStream_t stream, cudaGraphicsResource_t cudaRes,
                                        const void* devPtr, size_t pitchBytes,
                                        int width, int height) {
    if (!cudaRes || !devPtr) return cudaErrorInvalidResourceHandle;

    cudaArray_t cudaArray = nullptr;
    cudaError_t err = cudaGraphicsMapResources(1, &cudaRes, 0);
    if (err != cudaSuccess) {
        std::cerr << "cudaGraphicsMapResources failed: " << cudaGetErrorString(err) << std::endl;
        return err;
    }

    err = cudaGraphicsSubResourceGetMappedArray(&cudaArray, cudaRes, 0, 0);
    if (err != cudaSuccess) {
        std::cerr << "cudaGraphicsSubResourceGetMappedArray failed: " << cudaGetErrorString(err) << std::endl;
        cudaGraphicsUnmapResources(1, &cudaRes, 0);
        return err;
    }

    // Copy device linear pitched memory to the array (device -> array, device-to-device)
    err = cudaMemcpy2DToArrayAsync(cudaArray, 0, 0,
                                   devPtr, pitchBytes,
                                   (size_t)width * 4u, height,
                                   cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy2DToArrayAsync failed: " << cudaGetErrorString(err) << std::endl;
        cudaGraphicsUnmapResources(1, &cudaRes, 0);
        return err;
    }

    // Unmap resource so GL can use it
    err = cudaGraphicsUnmapResources(1, &cudaRes, 0);
    if (err != cudaSuccess) {
        std::cerr << "cudaGraphicsUnmapResources failed: " << cudaGetErrorString(err) << std::endl;
        return err;
    }

    return cudaSuccess;
}
