cmake_minimum_required(VERSION 3.22.1)
project(dualcam_rknn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(RKNN_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

add_library(rknnrt SHARED IMPORTED)
set_target_properties(rknnrt PROPERTIES
    IMPORTED_LOCATION "${RKNN_LIB_DIR}/librknnrt.so"
)

add_library(dualcam_rknn SHARED
    rknn_face_engine.cpp
    jni_bridge.cpp
)

target_include_directories(dualcam_rknn PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(dualcam_rknn
    rknnrt
    log
    android
)
