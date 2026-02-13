cmake_minimum_required(VERSION 3.10)

project(yolov11)

add_definitions(-std=c++11)
add_definitions(-DAPI_EXPORTS)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_BUILD_TYPE Debug)

set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
enable_language(CUDA)

include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/plugin)

# include and link dirs of cuda and tensorrt, you need adapt them if yours are different
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  message("embed_platform on")
  include_directories(/usr/local/cuda/targets/aarch64-linux/include)
  link_directories(/usr/local/cuda/targets/aarch64-linux/lib)
else()
  message("embed_platform off")

  # cuda
  include_directories(/usr/local/cuda/include)
  link_directories(/usr/local/cuda/lib64)

  # tensorrt - Docker container stiqy_v2 uses TensorRT 10.9 at /usr/include/TensorRT10
  # Check if we're in the Docker container or host
  if(EXISTS "/usr/include/TensorRT10")
    message("Using TensorRT from Docker container: /usr/include/TensorRT10")
    include_directories(/usr/include/TensorRT10)
    link_directories(/usr/lib/TensorRT10)
  elseif(EXISTS "/workspace/shared/TensorRT-8.6.1.6")
    message("Using TensorRT from /workspace/shared/TensorRT-8.6.1.6")
    include_directories(/workspace/shared/TensorRT-8.6.1.6/include)
    link_directories(/workspace/shared/TensorRT-8.6.1.6/lib)
  else()
    message(WARNING "TensorRT not found in expected locations. Please set TENSORRT_DIR.")
    # Fallback to system paths (check for header)
    if(EXISTS "/usr/include/NvInfer.h")
       message("Found TensorRT header in /usr/include")
       include_directories(/usr/include)
       link_directories(/usr/lib/x86_64-linux-gnu)
    else()
       include_directories(/usr/include)
       link_directories(/usr/lib/x86_64-linux-gnu)
    endif()
  endif()
endif()

add_library(myplugins SHARED ${PROJECT_SOURCE_DIR}/plugin/yololayer.cu)
target_link_libraries(myplugins nvinfer cudart)

find_package(OpenCV)
include_directories(${OpenCV_INCLUDE_DIRS})

find_package(OpenGL REQUIRED)
find_library(GLEW_LIBRARY NAMES GLEW glew PATHS /usr/lib /usr/lib64 /usr/local/lib)
find_library(GLFW_LIBRARY NAMES glfw glfw3 PATHS /usr/lib /usr/lib64 /usr/local/lib)

file(GLOB_RECURSE SRCS ${PROJECT_SOURCE_DIR}/src/*.cpp ${PROJECT_SOURCE_DIR}/src/*.cu)

add_executable(yolo11_seg ${PROJECT_SOURCE_DIR}/yolo11_seg.cpp ${SRCS})
target_link_libraries(yolo11_seg nvinfer)
target_link_libraries(yolo11_seg cudart)
target_link_libraries(yolo11_seg myplugins)
target_link_libraries(yolo11_seg ${OpenCV_LIBS})
if (GLEW_LIBRARY)
  target_link_libraries(yolo11_seg ${GLEW_LIBRARY})
endif()
if (GLFW_LIBRARY)
  target_link_libraries(yolo11_seg ${GLFW_LIBRARY})
endif()
if (OPENGL_LIBRARIES)
  target_link_libraries(yolo11_seg ${OPENGL_LIBRARIES})
endif()

