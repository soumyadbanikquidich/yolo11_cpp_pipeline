// YOLO11 Segmentation Inference with Full GPU Postprocessing & Live OpenGL Display
// Adapted from tensorrtx YOLOv8 segmentation implementation

#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include "cuda_utils.h"
#include "logging.h"
#include "model.h"
#include "postprocess.h"
#include "preprocess.h"
#include "utils.h"
#include <chrono>
#include <unordered_map>
#include <algorithm>
#include <cmath>

// GL & Interop
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "gl_interop.h"
#include "convert_to_rgba.h"

Logger gLogger;
using namespace nvinfer1;

// Output sizes
const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// Persistent GPU buffers
static float* g_compacted_masks_device = nullptr;
static int* g_final_count_device = nullptr;
static int* g_mapping_device = nullptr;
static float* g_final_masks_device = nullptr;

// Allocate persistent buffers
void prepare_buffers(ICudaEngine* engine, float** buffers, void** device_buffers, 
                    float** decode_ptr_host, float** decode_ptr_device,
                    float** output_buffer_host, float** output_seg_buffer_host) {
    
    // Allocate host output buffers
    *decode_ptr_host = new float[1 + kMaxNumOutputBbox * bbox_element];
    *output_buffer_host = new float[kBatchSize * kOutputSize];
    *output_seg_buffer_host = new float[kBatchSize * kOutputSegSize];

    // Allocate device buffers
    // 0: input, 1: detection output, 2: prototype masks
    int input_size = kBatchSize * 3 * kInputH * kInputW;
    CUDA_CHECK(cudaMalloc((void**)&device_buffers[0], input_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&device_buffers[1], kBatchSize * kOutputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&device_buffers[2], kBatchSize * kOutputSegSize * sizeof(float)));

    // Allocate decode buffer (for NMS results)
    CUDA_CHECK(cudaMalloc((void**)decode_ptr_device, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element)));

    // Parameters for postprocessing
    int model_bboxes = 8400; // YOLO11 defaults roughly, will be read from engine logic ideally but here hardcoded/passed? 
    // Actually infer_gpu takes model_bboxes. We'll get it from engine dims logic if generic, 
    // but for YOLO11 seg with 1312x768 stride 32 -> 41x24 grid etc.
    // We'll calculate it or assume standard.
    
    // Allocate persistent buffers if null
    if (g_final_count_device == nullptr) {
        CUDA_CHECK(cudaMalloc((void**)&g_final_count_device, sizeof(int)));
        CUDA_CHECK(cudaMalloc((void**)&g_compacted_masks_device, sizeof(float) * (kMaxNumOutputBbox * 32)));
        CUDA_CHECK(cudaMalloc((void**)&g_mapping_device, sizeof(int) * kMaxNumOutputBbox));
        CUDA_CHECK(cudaMalloc((void**)&g_final_masks_device, 
                              sizeof(float) * kMaxNumOutputBbox * kInputH * kInputW));
    }
}

void infer_gpu(IExecutionContext& context, cudaStream_t& stream, void** buffers, 
               float* decode_ptr_host, float* decode_ptr_device, int model_bboxes,
               int& out_num_dets, float** out_masks_device, int** out_mapping_device) {
    
    // TensorRT 10 API (enqueueV3)
    // We need to set tensor addresses for inputs and outputs explicitly.
    context.setTensorAddress(kInputTensorName, buffers[0]);
    context.setTensorAddress(kOutputTensorName, buffers[1]);
    context.setTensorAddress(kProtoTensorName, buffers[2]);

    context.enqueueV3(stream);
    
    // Initialize decode buffer
    CUDA_CHECK(cudaMemsetAsync(decode_ptr_device, 0, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), stream));
    
    // Step 1: Decode
    cuda_decode_seg((float*)buffers[1], model_bboxes, kConfThresh, decode_ptr_device, kMaxNumOutputBbox, stream);
    
    // Step 2: NMS
    cuda_nms(decode_ptr_device, kNmsThresh, kMaxNumOutputBbox, stream);
    
    // Step 3: Compact and Gather
    cuda_compact_and_gather_masks(decode_ptr_device, g_final_count_device, g_compacted_masks_device, 
                                  g_mapping_device, kMaxNumOutputBbox, stream);
    
    // Sync count (needed for next steps logic on host if we wanted to skip, but we do all on gpu)
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int num_dets = 0;
    CUDA_CHECK(cudaMemcpy(&num_dets, g_final_count_device, sizeof(int), cudaMemcpyDeviceToHost));
    
    if (num_dets > 0) {
        int proto_h = kInputH / 4;
        int proto_w = kInputW / 4;
        
        // Step 4: Process Masks
        cuda_process_mask((const float*)buffers[2], g_compacted_masks_device, g_final_masks_device, 
                         num_dets, proto_h, proto_w, kInputH, kInputW, stream);
        
        // Step 5: Blur
        cuda_blur_masks(g_final_masks_device, num_dets, kInputH, kInputW, stream);
        
        // Step 6: Clip
        cuda_clip_masks(g_final_masks_device, decode_ptr_device, g_mapping_device, num_dets, 
                       kInputH, kInputW, kMaxNumOutputBbox, stream);
    }
    
    // Copy decode buffer back to host (optional for purely GPU viz, but useful for logic)
    CUDA_CHECK(cudaMemcpyAsync(decode_ptr_host, decode_ptr_device,
                               sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), 
                               cudaMemcpyDeviceToHost, stream));
    
    // Return pointers
    out_num_dets = num_dets;
    *out_masks_device = g_final_masks_device;
    *out_mapping_device = g_mapping_device;
}

// Function to run video inference with live OpenGL display
void run_video(IExecutionContext* context, cudaStream_t stream, void** device_buffers, 
               float* decode_ptr_host, float* decode_ptr_device, int model_bboxes, 
               const std::string& video_path) {
    
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open video " << video_path << std::endl;
        return;
    }

    if (!glfwInit()) {
        std::cerr << "Error: Failed to init GLFW" << std::endl;
        return;
    }

    GLFWwindow* window = glfwCreateWindow(1280, 720, "YOLO11 Segmentation (Live)", NULL, NULL);
    if (!window) {
        std::cerr << "Error: Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(0); // Disable VSync for max FPS

    if (glewInit() != GLEW_OK) {
        std::cerr << "Error: Failed to init GLEW" << std::endl;
        return;
    }

    // Create OpenGL Texture
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    // Allocate texture with Network Input Size (we visualize the padded input)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, kInputW, kInputH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glBindTexture(GL_TEXTURE_2D, 0);

    // Register CUDA Resource
    cudaGraphicsResource_t cudaRes;
    cudaError_t err = cudaGraphicsGLRegisterImage(&cudaRes, texture, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);
    if (err != cudaSuccess) {
        std::cerr << "Error: Failed to register GL image for interop: " << cudaGetErrorString(err) << std::endl;
        return;
    }

    // Allocate temp buffer for RGBA conversion
    unsigned char* rgba_device = nullptr;
    CUDA_CHECK(cudaMalloc(&rgba_device, kInputW * kInputH * 4));

    // Allocate persistent buffer for temporal EMA blending (anti-flicker)
    int total_image_elements = 3 * kInputW * kInputH; // planar RGB
    float* prev_frame_device = nullptr;
    CUDA_CHECK(cudaMalloc(&prev_frame_device, total_image_elements * sizeof(float)));
    CUDA_CHECK(cudaMemset(prev_frame_device, 0, total_image_elements * sizeof(float)));
    bool first_frame = true;
    const float ema_alpha = 0.7f; // Higher = less smoothing, lower = more smoothing

    std::cout << "Starting video inference loop (EMA alpha=" << ema_alpha << ")..." << std::endl;
    
    cv::Mat frame;
    int frame_count = 0;
    auto start_time = std::chrono::high_resolution_clock::now();

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        
        cap >> frame;
        if (frame.empty()) {
            std::cout << "End of video" << std::endl;
            cap.set(cv::CAP_PROP_POS_FRAMES, 0); // Loop
            continue;
        }
        // std::cout << "Frame read" << std::endl;

        // Preprocess: Copy frame to device_buffers[0] (normalized float 0-1, padded)
        std::vector<cv::Mat> batch = {frame};
        cuda_batch_preprocess(batch, (float*)device_buffers[0], kInputW, kInputH, stream);
        // std::cout << "Preprocess done" << std::endl;

        // Inference
        int num_dets = 0;
        float* masks_device = nullptr;
        int* mapping_device = nullptr;
        infer_gpu(*context, stream, device_buffers, decode_ptr_host, decode_ptr_device, 
                  model_bboxes, num_dets, &masks_device, &mapping_device);
        // std::cout << "Inference done: " << num_dets << std::endl;
        
        // Draw Results on GPU (directly modification of device_buffers[0])
        cuda_draw_results((float*)device_buffers[0], masks_device, decode_ptr_device, 
                         mapping_device, num_dets, 1, 0.40f, kInputW, kInputH, kMaxNumOutputBbox, stream);

        // Temporal EMA blending (anti-flicker)
        if (first_frame) {
            // Initialize previous frame buffer with first frame's result
            CUDA_CHECK(cudaMemcpyAsync(prev_frame_device, (float*)device_buffers[0],
                                       total_image_elements * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            first_frame = false;
        } else {
            cuda_temporal_blend((float*)device_buffers[0], prev_frame_device, ema_alpha, total_image_elements, stream);
        }

        // Convert Float Planar (buffers[0]) to RGBA8 Interleaved (rgba_device)
        convertPlanarFloatToRGBAAsync((float*)device_buffers[0], rgba_device, kInputW, kInputH, stream);
        // std::cout << "Convert done" << std::endl;

        // Upload to GL Texture
        uploadDeviceRGBAtoGLTexture(stream, cudaRes, rgba_device, kInputW * 4, kInputW, kInputH);
        // std::cout << "Upload done" << std::endl;
        
        // Render Quad
        int display_w, display_h;
        glfwGetFramebufferSize(window, &display_w, &display_h);
        glViewport(0, 0, display_w, display_h);
        glClear(GL_COLOR_BUFFER_BIT);
        
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, texture);
        glBegin(GL_QUADS);
        // Map texture to quad. Note coordinate systems.
        // OpenGL Texture: (0,0) bottom-left? OpenCV/CUDA image implies top-left origin usually.
        // We flip Y to match.
        glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, 1.0f);
        glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 1.0f);
        glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, -1.0f);
        glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f, -1.0f);
        glEnd();
        glDisable(GL_TEXTURE_2D);

        glfwSwapBuffers(window);
        // std::cout << "Swap done" << std::endl;
        
        frame_count++;
        if (frame_count % 30 == 0) {
            auto now = std::chrono::high_resolution_clock::now();
            double fps = 30.0 / std::chrono::duration<double>(now - start_time).count();
            std::cout << "FPS: " << fps << std::endl;
            start_time = now;
        }
    }

    CUDA_CHECK(cudaFree(rgba_device));
    CUDA_CHECK(cudaFree(prev_frame_device));
    glfwDestroyWindow(window);
    glfwTerminate();
}

// ... legacy draw_mask_bbox_gpu (kept for image mode compatibility) ...
void draw_mask_bbox_gpu(cv::Mat& img, const float* decode_ptr_host, float* masks_device, 
                        int* mapping_device, int num_dets, std::unordered_map<int, std::string>& labels_map) {
    // Copy masks from device to host
    std::vector<float> masks_host(num_dets * kInputH * kInputW);
    CUDA_CHECK(cudaMemcpy(masks_host.data(), masks_device, 
                         sizeof(float) * num_dets * kInputH * kInputW, cudaMemcpyDeviceToHost));
    
    std::vector<int> mapping_host(kMaxNumOutputBbox);
    CUDA_CHECK(cudaMemcpy(mapping_host.data(), mapping_device, 
                         sizeof(int) * kMaxNumOutputBbox, cudaMemcpyDeviceToHost));
    
    static std::vector<cv::Scalar> colors;
    if (colors.empty()) {
        for (int i = 0; i < 100; ++i) colors.push_back(cv::Scalar(rand()%256, rand()%256, rand()%256));
    }

    float r_w = kInputW / (float)img.cols;
    float r_h = kInputH / (float)img.rows;
    float scale = std::min(r_w, r_h);
    float pad_w = (kInputW - img.cols * scale) / 2.0f;
    float pad_h = (kInputH - img.rows * scale) / 2.0f;
    
    int count = static_cast<int>(decode_ptr_host[0]);
    count = std::min(count, kMaxNumOutputBbox);
    
    for (int i = 0; i < count; ++i) {
        const float* det = decode_ptr_host + 1 + i * bbox_element;
        if ((int)det[6] != 1) continue;
        int compacted_idx = mapping_host[i];
        if (compacted_idx < 0 || compacted_idx >= num_dets) continue;
        
        float left = (det[0] - pad_w) / scale;
        float top = (det[1] - pad_h) / scale;
        float right = (det[2] - pad_w) / scale;
        float bottom = (det[3] - pad_h) / scale;
        
        left = std::max(0.0f, std::min(left, (float)img.cols));
        top = std::max(0.0f, std::min(top, (float)img.rows));
        right = std::max(0.0f, std::min(right, (float)img.cols));
        bottom = std::max(0.0f, std::min(bottom, (float)img.rows));

        const float* mask_ptr = masks_host.data() + compacted_idx * kInputH * kInputW;
        cv::Mat mask_mat(kInputH, kInputW, CV_32FC1, const_cast<float*>(mask_ptr));
        cv::Mat mask_binary;
        cv::threshold(mask_mat, mask_binary, 0.5, 1.0, cv::THRESH_BINARY);
        mask_binary.convertTo(mask_binary, CV_8UC1, 255);
        
        int roi_x = std::max(0, std::min((int)std::round(pad_w), kInputW - 1));
        int roi_y = std::max(0, std::min((int)std::round(pad_h), kInputH - 1));
        int roi_w = std::max(1, std::min((int)std::round(img.cols * scale), kInputW - roi_x));
        int roi_h = std::max(1, std::min((int)std::round(img.rows * scale), kInputH - roi_y));
        
        cv::Rect roi(roi_x, roi_y, roi_w, roi_h);
        cv::Mat mask_cropped = mask_binary(roi);
        cv::Mat mask_resized;
        cv::resize(mask_cropped, mask_resized, img.size());
        
        cv::Scalar color = colors[(int)det[5] % colors.size()];
        cv::Mat colored_mask(img.size(), CV_8UC3, color);
        cv::Mat mask_rgb;
        cv::cvtColor(mask_resized, mask_rgb, cv::COLOR_GRAY2BGR);
        cv::bitwise_and(colored_mask, mask_rgb, colored_mask);
        cv::addWeighted(img, 1.0, colored_mask, 0.5, 0, img);
        
        cv::Rect box((int)left, (int)top, (int)(right - left), (int)(bottom - top));
        cv::rectangle(img, box, color, 2);
    }
}


int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << std::endl;
        std::cerr << "  Serialize: ./yolo11_seg -s .wts .engine [n/s/m/l/x]" << std::endl;
        std::cerr << "  Images:    ./yolo11_seg -d .engine img_dir [c/g]" << std::endl;
        std::cerr << "  Video:     ./yolo11_seg -v .engine video_file" << std::endl;
        return -1;
    }

    cudaSetDevice(kGpuId);
    cuda_preprocess_init(kMaxInputImageSize);

    // Parse Mode
    std::string mode = std::string(argv[1]);
    
    // SERIALIZE MODE
    if (mode == "-s") {
        if (argc != 5) return -1;
        std::string wts_name = std::string(argv[2]);
        std::string engine_name = std::string(argv[3]);
        std::string type = std::string(argv[4]);
        float gd = 0.0f, gw = 0.0f;
        int max_channels = 0;
        if (type == "n") { gd=0.50; gw=0.25; max_channels=1024; }
        else if (type == "s") { gd=0.50; gw=0.50; max_channels=1024; }
        else if (type == "m") { gd=0.50; gw=1.00; max_channels=512; }
        else if (type == "l") { gd=1.00; gw=1.00; max_channels=512; }
        else if (type == "x") { gd=1.00; gw=1.50; max_channels=512; } // Approx check
        else { gd=1.00; gw=1.25; max_channels=512; } // Default/Custom

        IHostMemory* modelStream{nullptr};
        IBuilder* builder = createInferBuilder(gLogger);
        IBuilderConfig* config = builder->createBuilderConfig();
        modelStream = buildEngineYolo11Seg(builder, config, DataType::kFLOAT, wts_name, gd, gw, max_channels, type);
        assert(modelStream != nullptr);
        delete config;
        delete builder;
        assert(modelStream != nullptr);
        std::ofstream p(engine_name, std::ios::binary);
        if (!p) { std::cerr << "could not open plan output file" << std::endl; return -1; }
        p.write(reinterpret_cast<const char*>(modelStream->data()), modelStream->size());
        delete modelStream;
        return 0;
    }

    // INFERENCE START
    std::string engine_name = std::string(argv[2]);
    std::ifstream file(engine_name, std::ios::binary);
    if (!file.good()) { std::cerr << "read " << engine_name << " error!" << std::endl; return -1; }
    
    char* trtModelStream = nullptr;
    size_t size = 0;
    file.seekg(0, file.end);
    size = file.tellg();
    file.seekg(0, file.beg);
    trtModelStream = new char[size];
    assert(trtModelStream);
    file.read(trtModelStream, size);
    file.close();

    IRuntime* runtime = createInferRuntime(gLogger);
    ICudaEngine* engine = runtime->deserializeCudaEngine(trtModelStream, size);
    IExecutionContext* context = engine->createExecutionContext();
    delete[] trtModelStream;

    // Use getTensorShape in TensorRT 10
    nvinfer1::Dims out_dims = engine->getTensorShape(kOutputTensorName);
    
    // Validate we can find tensors (optional but good for debug)
    // In TRT 10 we don't use getBindingIndex. We use names directly.
    
    int output_size = 1;
    for (int j=0; j<out_dims.nbDims; j++) output_size *= out_dims.d[j];
    
    // Calculate model bboxes (grid size) (8400 usually)
    int model_bboxes = 8400; 
    
    // So d[2] is 8400.
    if (out_dims.nbDims == 3) {
        model_bboxes = out_dims.d[2];
    }
    std::cout << "Model Anchors: " << model_bboxes << std::endl;

    // Buffers
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    
    float* decode_ptr_host = nullptr;
    float* output_buffer_host = nullptr;
    float* output_seg_buffer_host = nullptr;
    void* device_buffers[3];
    float* decode_ptr_device = nullptr;
    
    prepare_buffers(engine, nullptr, device_buffers, &decode_ptr_host, 
                   &decode_ptr_device, &output_buffer_host, &output_seg_buffer_host);

    if (mode == "-v") {
        std::string video_path = std::string(argv[3]);
        run_video(context, stream, device_buffers, decode_ptr_host, decode_ptr_device, model_bboxes, video_path);
    } 
    else if (mode == "-d") {
        std::string img_dir = std::string(argv[3]);
        std::string type = (argc > 4) ? std::string(argv[4]) : "g"; // default gpu
        
        std::vector<std::string> file_names;
        if (read_files_in_dir(img_dir.c_str(), file_names) == 0) {
            // Batch processing logic (simplified from previous)
            std::cout << "Processing " << file_names.size() << " images..." << std::endl;
            // ... Loop images ...
            // Just copying the essential part for compactness in this tool call
            int fcount = 0;
            for (const auto& name : file_names) {
                cv::Mat img = cv::imread(img_dir + "/" + name);
                if (img.empty()) continue;
                std::vector<cv::Mat> batch = {img};
                cuda_batch_preprocess(batch, (float*)device_buffers[0], kInputW, kInputH, stream);
                
                int num_dets = 0;
                float* masks_device = nullptr;
                int* mapping_device = nullptr;
                infer_gpu(*context, stream, device_buffers, decode_ptr_host, decode_ptr_device, 
                          model_bboxes, num_dets, &masks_device, &mapping_device);
                
                std::unordered_map<int, std::string> labels_map; // Empty for now
                draw_mask_bbox_gpu(img, decode_ptr_host, masks_device, mapping_device, num_dets, labels_map);
                cv::imwrite("_" + name, img);
                fcount++;
            }
            std::cout << "Processed " << fcount << " images" << std::endl;
        }
    }

    // Cleanup
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(device_buffers[0]));
    CUDA_CHECK(cudaFree(device_buffers[1]));
    CUDA_CHECK(cudaFree(device_buffers[2]));
    // ... free others ...
    delete context;
    delete engine;
    delete runtime;
    cuda_preprocess_destroy();
    return 0;
}
