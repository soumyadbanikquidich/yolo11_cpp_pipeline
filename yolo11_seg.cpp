// YOLO11 Segmentation Inference with Full GPU Postprocessing
// Adapted from tensorrtx YOLOv8 segmentation implementation
// All mask operations (decode, combine, blur, clip) run entirely on GPU
//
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

Logger gLogger;
using namespace nvinfer1;

// Output sizes - YOLO11 segmentation has same structure as YOLOv8
const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// Persistent GPU buffers (allocate once, reuse per-frame to avoid cudaMalloc/cudaFree overhead)
static float* g_compacted_masks_device = nullptr;
static int* g_final_count_device = nullptr;
static int* g_mapping_device = nullptr;
static float* g_final_masks_device = nullptr;

// CPU fallback mask processing (used only for CPU post-processing mode)
static cv::Rect get_downscale_rect(float bbox[4], float scale) {
    float left = bbox[0];
    float top = bbox[1];
    float right = bbox[0] + bbox[2];
    float bottom = bbox[1] + bbox[3];

    left = left < 0 ? 0 : left;
    top = top < 0 ? 0 : top;
    right = right > kInputW ? kInputW : right;
    bottom = bottom > kInputH ? kInputH : bottom;

    left /= scale;
    top /= scale;
    right /= scale;
    bottom /= scale;
    return cv::Rect(int(left), int(top), int(right - left), int(bottom - top));
}

std::vector<cv::Mat> process_mask_cpu(const float* proto, int proto_size, std::vector<Detection>& dets) {
    std::vector<cv::Mat> masks;
    for (size_t i = 0; i < dets.size(); i++) {
        cv::Mat mask_mat = cv::Mat::zeros(kInputH / 4, kInputW / 4, CV_32FC1);
        auto r = get_downscale_rect(dets[i].bbox, 4);

        for (int x = r.x; x < r.x + r.width; x++) {
            for (int y = r.y; y < r.y + r.height; y++) {
                float e = 0.0f;
                for (int j = 0; j < 32; j++) {
                    e += dets[i].mask[j] * proto[j * proto_size / 32 + y * mask_mat.cols + x];
                }
                e = 1.0f / (1.0f + expf(-e));
                mask_mat.at<float>(y, x) = e;
            }
        }
        cv::resize(mask_mat, mask_mat, cv::Size(kInputW, kInputH));
        masks.push_back(mask_mat);
    }
    return masks;
}

void serialize_engine(std::string& wts_name, std::string& engine_name, std::string& type, float& gd, float& gw,
                      int& max_channels) {
    IBuilder* builder = createInferBuilder(gLogger);
    IBuilderConfig* config = builder->createBuilderConfig();
    IHostMemory* serialized_engine = nullptr;

    serialized_engine = buildEngineYolo11Seg(builder, config, DataType::kFLOAT, wts_name, gd, gw, max_channels, type);

    assert(serialized_engine);
    std::ofstream p(engine_name, std::ios::binary);
    if (!p) {
        std::cout << "could not open plan output file" << std::endl;
        assert(false);
    }
    p.write(reinterpret_cast<const char*>(serialized_engine->data()), serialized_engine->size());

    delete serialized_engine;
    delete config;
    delete builder;
}

void deserialize_engine(std::string& engine_name, IRuntime** runtime, ICudaEngine** engine,
                        IExecutionContext** context) {
    std::ifstream file(engine_name, std::ios::binary);
    if (!file.good()) {
        std::cerr << "read " << engine_name << " error!" << std::endl;
        assert(false);
    }
    size_t size = 0;
    file.seekg(0, file.end);
    size = file.tellg();
    file.seekg(0, file.beg);
    char* serialized_engine = new char[size];
    assert(serialized_engine);
    file.read(serialized_engine, size);
    file.close();

    *runtime = createInferRuntime(gLogger);
    assert(*runtime);
    *engine = (*runtime)->deserializeCudaEngine(serialized_engine, size);
    assert(*engine);
    *context = (*engine)->createExecutionContext();
    assert(*context);
    delete[] serialized_engine;
}

void prepare_buffer(ICudaEngine* engine, float** input_buffer_device, float** output_buffer_device,
                    float** output_seg_buffer_device, float** output_buffer_host, float** output_seg_buffer_host,
                    float** decode_ptr_host, float** decode_ptr_device, std::string cuda_post_process) {
    // TensorRT 10 API: use getNbIOTensors instead of getNbBindings
    assert(engine->getNbIOTensors() == 3);
    
    // Create GPU buffers on device
    CUDA_CHECK(cudaMalloc((void**)input_buffer_device, kBatchSize * 3 * kInputH * kInputW * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)output_buffer_device, kBatchSize * kOutputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)output_seg_buffer_device, kBatchSize * kOutputSegSize * sizeof(float)));

    if (cuda_post_process == "c") {
        *output_buffer_host = new float[kBatchSize * kOutputSize];
        *output_seg_buffer_host = new float[kBatchSize * kOutputSegSize];
    } else if (cuda_post_process == "g") {
        if (kBatchSize > 1) {
            std::cerr << "Do not yet support GPU post processing for multiple batches" << std::endl;
            exit(0);
        }
        // Allocate memory for decode_ptr_host and copy to device
        *decode_ptr_host = new float[1 + kMaxNumOutputBbox * bbox_element];
        CUDA_CHECK(cudaMalloc((void**)decode_ptr_device, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element)));
        
        // Allocate persistent GPU buffers for segmentation
        if (g_final_count_device == nullptr) {
            CUDA_CHECK(cudaMalloc((void**)&g_final_count_device, sizeof(int)));
        }
        if (g_compacted_masks_device == nullptr) {
            CUDA_CHECK(cudaMalloc((void**)&g_compacted_masks_device, sizeof(float) * (kMaxNumOutputBbox * 32)));
        }
        if (g_mapping_device == nullptr) {
            CUDA_CHECK(cudaMalloc((void**)&g_mapping_device, sizeof(int) * kMaxNumOutputBbox));
        }
        if (g_final_masks_device == nullptr) {
            // Allocate space for max detections * full resolution masks
            CUDA_CHECK(cudaMalloc((void**)&g_final_masks_device, 
                                 sizeof(float) * kMaxNumOutputBbox * kInputH * kInputW));
        }
    }
}

void infer_gpu(IExecutionContext& context, cudaStream_t& stream, void** buffers, 
               float* decode_ptr_host, float* decode_ptr_device, int model_bboxes,
               int& out_num_dets, float** out_masks_device, int** out_mapping_device) {
    // GPU-only segmentation inference pipeline
    
    auto start = std::chrono::system_clock::now();
    
    // TensorRT 10 API: use setTensorAddress and enqueueV3 instead of enqueueV2
    context.setTensorAddress(kInputTensorName, buffers[0]);
    context.setTensorAddress(kOutputTensorName, buffers[1]);
    context.setTensorAddress(kProtoTensorName, buffers[2]);
    context.enqueueV3(stream);
    
    // Initialize decode buffer
    CUDA_CHECK(cudaMemsetAsync(decode_ptr_device, 0, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), stream));
    
    // Step 1: Decode raw detections and copy mask coefficients
    cuda_decode_seg((float*)buffers[1], model_bboxes, kConfThresh, decode_ptr_device, kMaxNumOutputBbox, stream);
    
    // Step 2: NMS
    cuda_nms(decode_ptr_device, kNmsThresh, kMaxNumOutputBbox, stream);
    
    // Step 3: Compact and gather mask coefficients for kept detections
    cuda_compact_and_gather_masks(decode_ptr_device, g_final_count_device, g_compacted_masks_device, 
                                  g_mapping_device, kMaxNumOutputBbox, stream);
    
    // Synchronize and get the number of detections
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int num_dets = 0;
    CUDA_CHECK(cudaMemcpy(&num_dets, g_final_count_device, sizeof(int), cudaMemcpyDeviceToHost));
    
    if (num_dets > 0) {
        int proto_h = kInputH / 4;
        int proto_w = kInputW / 4;
        
        // Step 4: Process masks - combine prototypes with mask coefficients
        cuda_process_mask((const float*)buffers[2], g_compacted_masks_device, g_final_masks_device, 
                         num_dets, proto_h, proto_w, kInputH, kInputW, stream);
        
        // Step 5: Blur masks to smooth edges
        cuda_blur_masks(g_final_masks_device, num_dets, kInputH, kInputW, stream);
        
        // Step 6: Clip masks to bounding boxes with soft padding
        cuda_clip_masks(g_final_masks_device, decode_ptr_device, g_mapping_device, num_dets, 
                       kInputH, kInputW, kMaxNumOutputBbox, stream);
    }
    
    // Copy decode buffer back to host for result processing
    CUDA_CHECK(cudaMemcpyAsync(decode_ptr_host, decode_ptr_device,
                               sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), 
                               cudaMemcpyDeviceToHost, stream));
    
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    auto end = std::chrono::system_clock::now();
    std::cout << "inference and gpu postprocess time: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << "ms" << std::endl;
    
    // Return results
    out_num_dets = num_dets;
    *out_masks_device = g_final_masks_device;
    *out_mapping_device = g_mapping_device;
}

void infer_cpu(IExecutionContext& context, cudaStream_t& stream, void** buffers, 
               float* output, float* output_seg, int batchsize) {
    // CPU postprocessing path (original behavior)
    auto start = std::chrono::system_clock::now();
    
    // TensorRT 10 API: use setTensorAddress and enqueueV3
    context.setTensorAddress(kInputTensorName, buffers[0]);
    context.setTensorAddress(kOutputTensorName, buffers[1]);
    context.setTensorAddress(kProtoTensorName, buffers[2]);
    context.enqueueV3(stream);
    
    std::cout << "kOutputSize:" << kOutputSize << std::endl;
    CUDA_CHECK(cudaMemcpyAsync(output, buffers[1], batchsize * kOutputSize * sizeof(float), 
                               cudaMemcpyDeviceToHost, stream));
    std::cout << "kOutputSegSize:" << kOutputSegSize << std::endl;
    CUDA_CHECK(cudaMemcpyAsync(output_seg, buffers[2], batchsize * kOutputSegSize * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    auto end = std::chrono::system_clock::now();
    std::cout << "inference time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
              << "ms" << std::endl;
}

void draw_mask_bbox_gpu(cv::Mat& img, const float* decode_ptr_host, float* masks_device, 
                        int* mapping_device, int num_dets, std::unordered_map<int, std::string>& labels_map) {
    // Copy masks from device to host
    std::vector<float> masks_host(num_dets * kInputH * kInputW);
    CUDA_CHECK(cudaMemcpy(masks_host.data(), masks_device, 
                         sizeof(float) * num_dets * kInputH * kInputW, cudaMemcpyDeviceToHost));
    
    // Copy mapping from device to host
    std::vector<int> mapping_host(kMaxNumOutputBbox);
    CUDA_CHECK(cudaMemcpy(mapping_host.data(), mapping_device, 
                         sizeof(int) * kMaxNumOutputBbox, cudaMemcpyDeviceToHost));
    
    // Random colors for each class
    static std::vector<cv::Scalar> colors;
    if (colors.empty()) {
        for (int i = 0; i < 100; ++i) {
            colors.push_back(cv::Scalar(rand() % 256, rand() % 256, rand() % 256));
        }
    }

    // Precompute scaling parameters for inverse transform (Network -> Original Image)
    float r_w = kInputW / (float)img.cols;
    float r_h = kInputH / (float)img.rows;
    float scale = std::min(r_w, r_h);
    float pad_w = (kInputW - img.cols * scale) / 2.0f;
    float pad_h = (kInputH - img.rows * scale) / 2.0f;
    
    // Process each detection
    int count = static_cast<int>(decode_ptr_host[0]);
    count = std::min(count, kMaxNumOutputBbox);
    
    for (int i = 0; i < count; ++i) {
        const float* det = decode_ptr_host + 1 + i * bbox_element;
        int keep_flag = static_cast<int>(det[6]);
        if (keep_flag != 1) continue;
        
        int compacted_idx = mapping_host[i];
        if (compacted_idx < 0 || compacted_idx >= num_dets) continue;
        
        // Transform box coordinates from Network space to Original Image space
        // removing padding and scaling up
        float left = (det[0] - pad_w) / scale;
        float top = (det[1] - pad_h) / scale;
        float right = (det[2] - pad_w) / scale;
        float bottom = (det[3] - pad_h) / scale;
        
        // Clamp to image bounds
        left = std::max(0.0f, std::min(left, (float)img.cols));
        top = std::max(0.0f, std::min(top, (float)img.rows));
        right = std::max(0.0f, std::min(right, (float)img.cols));
        bottom = std::max(0.0f, std::min(bottom, (float)img.rows));

        float conf = det[4];
        int class_id = static_cast<int>(det[5]);
        
        // Get the mask for this detection
        const float* mask_ptr = masks_host.data() + compacted_idx * kInputH * kInputW;
        
        // Create mask image (in Network space 1312x768)
        cv::Mat mask_mat(kInputH, kInputW, CV_32FC1, const_cast<float*>(mask_ptr));
        cv::Mat mask_binary;
        cv::threshold(mask_mat, mask_binary, 0.5, 1.0, cv::THRESH_BINARY);
        mask_binary.convertTo(mask_binary, CV_8UC1, 255);
        
        // Crop the valid area (remove padding) from the mask
        int roi_x = std::max(0, std::min((int)std::round(pad_w), kInputW - 1));
        int roi_y = std::max(0, std::min((int)std::round(pad_h), kInputH - 1));
        int roi_w = std::max(1, std::min((int)std::round(img.cols * scale), kInputW - roi_x));
        int roi_h = std::max(1, std::min((int)std::round(img.rows * scale), kInputH - roi_y));
        
        cv::Rect roi(roi_x, roi_y, roi_w, roi_h);
        cv::Mat mask_cropped = mask_binary(roi);

        // Resize the cropped mask to match original image size
        cv::Mat mask_resized;
        cv::resize(mask_cropped, mask_resized, img.size());
        
        // Apply colored mask overlay
        cv::Scalar color = colors[class_id % colors.size()];
        cv::Mat colored_mask(img.size(), CV_8UC3, color);
        cv::Mat mask_rgb;
        cv::cvtColor(mask_resized, mask_rgb, cv::COLOR_GRAY2BGR);
        cv::bitwise_and(colored_mask, mask_rgb, colored_mask);
        cv::addWeighted(img, 1.0, colored_mask, 0.5, 0, img);
        
        // Draw bounding box
        cv::Rect box(static_cast<int>(left), static_cast<int>(top), 
                     static_cast<int>(right - left), static_cast<int>(bottom - top));
        cv::rectangle(img, box, color, 2);
        
        // Draw label
        std::string label = labels_map.count(class_id) ? labels_map[class_id] : std::to_string(class_id);
        label += ": " + std::to_string(conf).substr(0, 4);
        int baseline;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::rectangle(img, cv::Point(left, top - text_size.height - 5), 
                     cv::Point(left + text_size.width, top), color, -1);
        cv::putText(img, label, cv::Point(left, top - 5), cv::FONT_HERSHEY_SIMPLEX, 0.5, 
                   cv::Scalar(255, 255, 255), 1);
    }
}

bool parse_args(int argc, char** argv, std::string& wts, std::string& engine, std::string& img_dir, std::string& type,
                std::string& cuda_post_process, std::string& labels_filename, float& gd, float& gw, int& max_channels) {
    if (argc < 4)
        return false;
    if (std::string(argv[1]) == "-s" && argc == 5) {
        wts = std::string(argv[2]);
        engine = std::string(argv[3]);
        std::string sub_type = std::string(argv[4]);
        if (sub_type[0] == 'n') {
            gd = 0.50;
            gw = 0.25;
            max_channels = 1024;
            type = "n";
        } else if (sub_type[0] == 's') {
            gd = 0.50;
            gw = 0.50;
            max_channels = 1024;
            type = "s";
        } else if (sub_type[0] == 'm') {
            gd = 0.50;
            gw = 1.00;
            max_channels = 512;
            type = "m";
        } else if (sub_type[0] == 'l') {
            gd = 1.0;
            gw = 1.0;
            max_channels = 512;
            type = "l";
        } else if (sub_type[0] == 'x') {
            gd = 1.0;
            gw = 1.50;
            max_channels = 512;
            type = "x";
        } else {
            return false;
        }
    } else if (std::string(argv[1]) == "-d" && argc == 6) {
        engine = std::string(argv[2]);
        img_dir = std::string(argv[3]);
        cuda_post_process = std::string(argv[4]);
        labels_filename = std::string(argv[5]);
    } else {
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    // yolo11_seg -s ../models/yolo11n-seg.wts ../models/yolo11n-seg.fp32.trt n
    // yolo11_seg -d ../models/yolo11n-seg.fp32.trt ../images c coco.txt  // CPU postprocess
    // yolo11_seg -d ../models/yolo11n-seg.fp32.trt ../images g coco.txt  // GPU postprocess
    cudaSetDevice(kGpuId);
    std::string wts_name;
    std::string engine_name;
    std::string img_dir;
    std::string type;
    std::string cuda_post_process;
    std::string labels_filename = "coco.txt";
    int model_bboxes;
    float gd = 0.0f, gw = 0.0f;
    int max_channels = 0;

    if (!parse_args(argc, argv, wts_name, engine_name, img_dir, type, cuda_post_process, labels_filename, gd, gw,
                    max_channels)) {
        std::cerr << "Arguments not right!" << std::endl;
        std::cerr << "./yolo11_seg -s [.wts] [.engine] [n/s/m/l/x]  // serialize model to plan file" << std::endl;
        std::cerr << "./yolo11_seg -d [.engine] ../images  [c/g] coco.txt // deserialize plan file and run inference"
                  << std::endl;
        return -1;
    }

    // Create a model using the API directly and serialize it to a file
    if (!wts_name.empty()) {
        serialize_engine(wts_name, engine_name, type, gd, gw, max_channels);
        return 0;
    }

    // Deserialize the engine from file
    IRuntime* runtime = nullptr;
    ICudaEngine* engine = nullptr;
    IExecutionContext* context = nullptr;
    deserialize_engine(engine_name, &runtime, &engine, &context);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cuda_preprocess_init(kMaxInputImageSize);
    // TensorRT 10 API: use getTensorShape instead of getBindingDimensions
    auto out_dims = engine->getTensorShape(kOutputTensorName);
    model_bboxes = out_dims.d[0];
    
    // Prepare cpu and gpu buffers
    float* device_buffers[3];
    float* output_buffer_host = nullptr;
    float* output_seg_buffer_host = nullptr;
    float* decode_ptr_host = nullptr;
    float* decode_ptr_device = nullptr;

    // Read images from directory
    std::vector<std::string> file_names;
    if (read_files_in_dir(img_dir.c_str(), file_names) < 0) {
        std::cerr << "read_files_in_dir failed." << std::endl;
        return -1;
    }

    std::unordered_map<int, std::string> labels_map;
    read_labels(labels_filename, labels_map);
    assert(kNumClass == labels_map.size());

    prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2], &output_buffer_host,
                   &output_seg_buffer_host, &decode_ptr_host, &decode_ptr_device, cuda_post_process);

    // Batch predict
    for (size_t i = 0; i < file_names.size(); i += kBatchSize) {
        // Get a batch of images
        std::vector<cv::Mat> img_batch;
        std::vector<std::string> img_name_batch;
        for (size_t j = i; j < i + kBatchSize && j < file_names.size(); j++) {
            cv::Mat img = cv::imread(img_dir + "/" + file_names[j]);
            img_batch.push_back(img);
            img_name_batch.push_back(file_names[j]);
        }
        
        // Preprocess
        cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);
        
        std::vector<std::vector<Detection>> res_batch;
        
        if (cuda_post_process == "c") {
            // CPU postprocessing path
            infer_cpu(*context, stream, (void**)device_buffers, output_buffer_host, output_seg_buffer_host, kBatchSize);
            
            // NMS
            batch_nms(res_batch, output_buffer_host, img_batch.size(), kOutputSize, kConfThresh, kNmsThresh);
            for (size_t b = 0; b < img_batch.size(); b++) {
                auto& res = res_batch[b];
                cv::Mat img = img_batch[b];
                auto masks = process_mask_cpu(&output_seg_buffer_host[b * kOutputSegSize], kOutputSegSize, res);
                draw_mask_bbox(img, res, masks, labels_map);
                cv::imwrite("_" + img_name_batch[b], img);
            }
        } else if (cuda_post_process == "g") {
            // GPU postprocessing path - all mask operations on GPU
            int num_dets = 0;
            float* masks_device = nullptr;
            int* mapping_device = nullptr;
            
            infer_gpu(*context, stream, (void**)device_buffers, decode_ptr_host, decode_ptr_device, 
                     model_bboxes, num_dets, &masks_device, &mapping_device);
            
            if (num_dets > 0) {
                for (size_t b = 0; b < img_batch.size(); b++) {
                    cv::Mat img = img_batch[b];
                    draw_mask_bbox_gpu(img, decode_ptr_host, masks_device, mapping_device, num_dets, labels_map);
                    cv::imwrite("_" + img_name_batch[b], img);
                }
            }
            
            std::cout << "GPU postprocess completed. Detected " << num_dets << " objects." << std::endl;
        }
    }

    // Release stream and buffers
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(device_buffers[0]));
    CUDA_CHECK(cudaFree(device_buffers[1]));
    CUDA_CHECK(cudaFree(device_buffers[2]));
    if (decode_ptr_device) CUDA_CHECK(cudaFree(decode_ptr_device));
    if (decode_ptr_host) delete[] decode_ptr_host;
    if (output_buffer_host) delete[] output_buffer_host;
    if (output_seg_buffer_host) delete[] output_seg_buffer_host;
    
    // Free persistent GPU buffers
    if (g_final_count_device) CUDA_CHECK(cudaFree(g_final_count_device));
    if (g_compacted_masks_device) CUDA_CHECK(cudaFree(g_compacted_masks_device));
    if (g_mapping_device) CUDA_CHECK(cudaFree(g_mapping_device));
    if (g_final_masks_device) CUDA_CHECK(cudaFree(g_final_masks_device));
    
    cuda_preprocess_destroy();
    
    // Destroy the engine
    delete context;
    delete engine;
    delete runtime;

    return 0;
}
