#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
#include "rknn_api.h"

namespace dualcam {

struct RknnFaceBox {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  // 5 landmarks: left_eye, right_eye, nose, left_mouth, right_mouth
  float kps[10];
};

struct RknnModelInfo {
  int input_w = 0;
  int input_h = 0;
  int input_c = 3;
  bool input_nhwc = true;
  bool model_normalizes_input = false;
  rknn_tensor_type input_type = RKNN_TENSOR_UINT8;
  std::string custom_string;
  std::string sdk_version;
};

struct IrRoiMetrics {
  float mean_luma = 0.0f;
  float std_luma = 0.0f;
  float edge_energy = 0.0f;
};

class RknnScrfdDetector {
 public:
  RknnScrfdDetector() = default;
  ~RknnScrfdDetector();

  bool init(const std::string& model_path, rknn_core_mask core_mask);
  void release();

  std::vector<RknnFaceBox> detectNv21(
      const uint8_t* nv21,
      int width,
      int height,
      float score_threshold,
      float nms_threshold);

  const RknnModelInfo& info() const { return info_; }

 private:
  struct StrideHeadMapping {
    int stride = 0;
    int score_idx = -1;
    int bbox_idx = -1;
    int kps_idx = -1;
    int num_anchors = 0;
  };

  rknn_context ctx_ = 0;
  bool initialized_ = false;
  std::mutex mutex_;
  RknnModelInfo info_;
  rknn_input_output_num io_num_{};
  std::vector<rknn_tensor_attr> input_attrs_;
  std::vector<rknn_tensor_attr> output_attrs_;
  std::vector<StrideHeadMapping> stride_heads_;

  std::vector<uint8_t> rgb_scratch_;
  std::vector<uint8_t> letterbox_u8_;
  std::vector<float> letterbox_f32_;
};

class RknnArcFaceRecognizer {
 public:
  RknnArcFaceRecognizer() = default;
  ~RknnArcFaceRecognizer();

  bool init(const std::string& model_path, rknn_core_mask core_mask);
  void release();

  /**
   * Aligns a face from an NV21 frame using its 5 landmarks into a 112x112 RGB crop
   * and extracts an L2-normalized 512-dim embedding on the RK3576 NPU.
   * Optionally writes the aligned 112x112 RGB bytes (112*112*3) to out_aligned_rgb.
   */
  bool extractEmbeddingNv21(
      const uint8_t* nv21,
      int width,
      int height,
      const float kps[10],
      std::vector<float>& out_embedding,
      std::vector<uint8_t>* out_aligned_rgb = nullptr);

  const RknnModelInfo& info() const { return info_; }
  int embeddingDim() const { return embedding_dim_; }

 private:
  rknn_context ctx_ = 0;
  bool initialized_ = false;
  std::mutex mutex_;
  RknnModelInfo info_;
  rknn_input_output_num io_num_{};
  std::vector<rknn_tensor_attr> input_attrs_;
  std::vector<rknn_tensor_attr> output_attrs_;
  int embedding_dim_ = 512;

  std::vector<uint8_t> rgb_scratch_;
  std::vector<uint8_t> aligned_rgb_u8_;
  std::vector<float> aligned_f32_;
};

// Utility functions
void nv21ToRgb(const uint8_t* nv21, int width, int height, uint8_t* rgb_out);
float computeNv21ChromaSaturation(const uint8_t* nv21, int width, int height);
IrRoiMetrics computeIrRoiMetrics(
    const uint8_t* nv21,
    int width,
    int height,
    float x1,
    float y1,
    float x2,
    float y2);

}  // namespace dualcam
