#include "rknn_face_engine.h"

#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>

#define LOG_TAG "DualCamRKNN"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace dualcam {

namespace {

constexpr int kAlignedSize = 112;
constexpr int kAnchorsPerCell = 2;

// Canonical InsightFace / ArcFace 5-point reference coordinates for 112x112 crop
constexpr float kArcFaceDst[5][2] = {
    {38.2946f, 51.6963f},  // Left eye
    {73.5318f, 51.5014f},  // Right eye
    {56.0252f, 71.7366f},  // Nose tip
    {41.5493f, 92.3655f},  // Left mouth
    {70.7299f, 92.2041f},  // Right mouth
};

bool readFileBytes(const std::string& path, std::vector<uint8_t>& out) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    LOGE("Failed to open RKNN model file: %s", path.c_str());
    return false;
  }
  const std::streamsize size = file.tellg();
  if (size <= 0) {
    LOGE("Empty RKNN model file: %s", path.c_str());
    return false;
  }
  file.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(size));
  return static_cast<bool>(file.read(reinterpret_cast<char*>(out.data()), size));
}

inline uint8_t clampByte(int v) {
  return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

void parseInputDims(const rknn_tensor_attr& attr, RknnModelInfo& info) {
  info.input_type = attr.type;
  if (attr.fmt == RKNN_TENSOR_NHWC || (attr.n_dims == 4 && attr.dims[3] == 3)) {
    info.input_nhwc = true;
    info.input_h = static_cast<int>(attr.dims[1]);
    info.input_w = static_cast<int>(attr.dims[2]);
    info.input_c = static_cast<int>(attr.dims[3]);
  } else if (attr.n_dims == 4) {
    info.input_nhwc = false;
    info.input_c = static_cast<int>(attr.dims[1]);
    info.input_h = static_cast<int>(attr.dims[2]);
    info.input_w = static_cast<int>(attr.dims[3]);
  }
}

void logModelAttrs(
    const char* label,
    rknn_context ctx,
    const std::vector<rknn_tensor_attr>& inputs,
    const std::vector<rknn_tensor_attr>& outputs,
    RknnModelInfo& info) {
  rknn_sdk_version ver{};
  if (rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)) == RKNN_SUCC) {
    info.sdk_version = std::string(ver.api_version) + " / drv " + std::string(ver.drv_version);
    LOGI("[%s] RKNN SDK: api=%s drv=%s", label, ver.api_version, ver.drv_version);
  }

  rknn_custom_string custom_str{};
  if (rknn_query(ctx, RKNN_QUERY_CUSTOM_STRING, &custom_str, sizeof(custom_str)) == RKNN_SUCC) {
    info.custom_string = std::string(custom_str.string);
    info.model_normalizes_input = !info.custom_string.empty();
    LOGI("[%s] custom_string='%s' normalizes_input=%d",
         label, info.custom_string.c_str(), info.model_normalizes_input ? 1 : 0);
  }

  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& a = inputs[i];
    LOGI("[%s] input[%zu] name=%s dims=[%u,%u,%u,%u] n_elems=%u fmt=%s type=%s qnt=%d zp=%d scale=%f",
         label, i, a.name, a.dims[0], a.dims[1], a.dims[2], a.dims[3],
         a.n_elems, get_format_string(a.fmt), get_type_string(a.type),
         a.qnt_type, a.zp, a.scale);
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& a = outputs[i];
    LOGI("[%s] output[%zu] name=%s dims=[%u,%u,%u,%u] n_dims=%u n_elems=%u fmt=%s type=%s",
         label, i, a.name, a.dims[0], a.dims[1], a.dims[2], a.dims[3],
         a.n_dims, a.n_elems, get_format_string(a.fmt), get_type_string(a.type));
  }
}

// Top-left anchored letterbox resize (matches InsightFace / Immich SCRFD preprocessing)
float letterboxRgb(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    uint8_t* dst_rgb,
    int dst_w,
    int dst_h) {
  const float scale = std::min(
      static_cast<float>(dst_w) / static_cast<float>(src_w),
      static_cast<float>(dst_h) / static_cast<float>(src_h));
  const int new_w = std::min(dst_w, std::max(1, static_cast<int>(std::round(src_w * scale))));
  const int new_h = std::min(dst_h, std::max(1, static_cast<int>(std::round(src_h * scale))));

  std::memset(dst_rgb, 0, static_cast<size_t>(dst_w) * dst_h * 3);

  const float inv_scale_x = static_cast<float>(src_w) / static_cast<float>(new_w);
  const float inv_scale_y = static_cast<float>(src_h) / static_cast<float>(new_h);

  for (int y = 0; y < new_h; ++y) {
    const float sy = (y + 0.5f) * inv_scale_y - 0.5f;
    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, src_h - 1);
    const int y1 = std::min(y0 + 1, src_h - 1);
    const float fy = std::clamp(sy - y0, 0.0f, 1.0f);
    const float fy0 = 1.0f - fy;

    const uint8_t* row0 = src_rgb + y0 * src_w * 3;
    const uint8_t* row1 = src_rgb + y1 * src_w * 3;
    uint8_t* dst_row = dst_rgb + y * dst_w * 3;

    for (int x = 0; x < new_w; ++x) {
      const float sx = (x + 0.5f) * inv_scale_x - 0.5f;
      const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, src_w - 1);
      const int x1 = std::min(x0 + 1, src_w - 1);
      const float fx = std::clamp(sx - x0, 0.0f, 1.0f);
      const float fx0 = 1.0f - fx;

      const float w00 = fy0 * fx0;
      const float w01 = fy0 * fx;
      const float w10 = fy * fx0;
      const float w11 = fy * fx;

      const uint8_t* p00 = row0 + x0 * 3;
      const uint8_t* p01 = row0 + x1 * 3;
      const uint8_t* p10 = row1 + x0 * 3;
      const uint8_t* p11 = row1 + x1 * 3;

      dst_row[x * 3 + 0] = clampByte(static_cast<int>(p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11 + 0.5f));
      dst_row[x * 3 + 1] = clampByte(static_cast<int>(p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11 + 0.5f));
      dst_row[x * 3 + 2] = clampByte(static_cast<int>(p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11 + 0.5f));
    }
  }
  return scale;
}

// 5-point similarity affine alignment (exact 2D Umeyama least-squares transform) -> 112x112 RGB
void alignFace5Points(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    const float src_kps[10],
    uint8_t* dst_rgb_112) {
  float src_mx = 0.0f, src_my = 0.0f;
  float dst_mx = 0.0f, dst_my = 0.0f;
  for (int i = 0; i < 5; ++i) {
    src_mx += src_kps[i * 2];
    src_my += src_kps[i * 2 + 1];
    dst_mx += kArcFaceDst[i][0];
    dst_my += kArcFaceDst[i][1];
  }
  src_mx /= 5.0f;
  src_my /= 5.0f;
  dst_mx /= 5.0f;
  dst_my /= 5.0f;

  float denom = 0.0f;
  float num_a = 0.0f;
  float num_b = 0.0f;
  for (int i = 0; i < 5; ++i) {
    const float sx = src_kps[i * 2] - src_mx;
    const float sy = src_kps[i * 2 + 1] - src_my;
    const float dx = kArcFaceDst[i][0] - dst_mx;
    const float dy = kArcFaceDst[i][1] - dst_my;
    denom += sx * sx + sy * sy;
    num_a += sx * dx + sy * dy;
    num_b += sx * dy - sy * dx;
  }

  if (denom < 1e-6f) {
    std::memset(dst_rgb_112, 0, kAlignedSize * kAlignedSize * 3);
    return;
  }

  // Forward similarity matrix M:
  // u = a * x - b * y + tx
  // v = b * x + a * y + ty
  const float a = num_a / denom;
  const float b = num_b / denom;
  const float tx = dst_mx - (a * src_mx - b * src_my);
  const float ty = dst_my - (b * src_mx + a * src_my);

  const float det = a * a + b * b;
  if (det < 1e-9f) {
    std::memset(dst_rgb_112, 0, kAlignedSize * kAlignedSize * 3);
    return;
  }

  // Inverse similarity matrix M^-1:
  // x = inv_a * (u - tx) + inv_b * (v - ty)
  // y = -inv_b * (u - tx) + inv_a * (v - ty)
  const float inv_a = a / det;
  const float inv_b = b / det;

  for (int v = 0; v < kAlignedSize; ++v) {
    const float dv = static_cast<float>(v) - ty;
    uint8_t* dst_row = dst_rgb_112 + v * kAlignedSize * 3;
    for (int u = 0; u < kAlignedSize; ++u) {
      const float du = static_cast<float>(u) - tx;
      const float sx = inv_a * du + inv_b * dv;
      const float sy = -inv_b * du + inv_a * dv;

      if (sx < 0.0f || sy < 0.0f || sx >= static_cast<float>(src_w - 1) || sy >= static_cast<float>(src_h - 1)) {
        const int ix = std::clamp(static_cast<int>(std::round(sx)), 0, src_w - 1);
        const int iy = std::clamp(static_cast<int>(std::round(sy)), 0, src_h - 1);
        const uint8_t* p = src_rgb + (iy * src_w + ix) * 3;
        dst_row[u * 3 + 0] = p[0];
        dst_row[u * 3 + 1] = p[1];
        dst_row[u * 3 + 2] = p[2];
        continue;
      }

      const int x0 = static_cast<int>(sx);
      const int y0 = static_cast<int>(sy);
      const int x1 = x0 + 1;
      const int y1 = y0 + 1;
      const float fx = sx - x0;
      const float fy = sy - y0;
      const float fx0 = 1.0f - fx;
      const float fy0 = 1.0f - fy;

      const float w00 = fy0 * fx0;
      const float w01 = fy0 * fx;
      const float w10 = fy * fx0;
      const float w11 = fy * fx;

      const uint8_t* p00 = src_rgb + (y0 * src_w + x0) * 3;
      const uint8_t* p01 = src_rgb + (y0 * src_w + x1) * 3;
      const uint8_t* p10 = src_rgb + (y1 * src_w + x0) * 3;
      const uint8_t* p11 = src_rgb + (y1 * src_w + x1) * 3;

      dst_row[u * 3 + 0] = clampByte(static_cast<int>(p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11 + 0.5f));
      dst_row[u * 3 + 1] = clampByte(static_cast<int>(p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11 + 0.5f));
      dst_row[u * 3 + 2] = clampByte(static_cast<int>(p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11 + 0.5f));
    }
  }
}

float computeIoU(const RknnFaceBox& a, const RknnFaceBox& b) {
  const float xx1 = std::max(a.x1, b.x1);
  const float yy1 = std::max(a.y1, b.y1);
  const float xx2 = std::min(a.x2, b.x2);
  const float yy2 = std::min(a.y2, b.y2);
  const float inter_w = std::max(0.0f, xx2 - xx1);
  const float inter_h = std::max(0.0f, yy2 - yy1);
  const float inter = inter_w * inter_h;
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float denom = area_a + area_b - inter;
  return denom > 1e-6f ? inter / denom : 0.0f;
}

std::vector<RknnFaceBox> applyNms(std::vector<RknnFaceBox>& candidates, float nms_threshold) {
  std::sort(candidates.begin(), candidates.end(), [](const RknnFaceBox& a, const RknnFaceBox& b) {
    return a.score > b.score;
  });
  std::vector<bool> suppressed(candidates.size(), false);
  std::vector<RknnFaceBox> kept;
  kept.reserve(candidates.size());

  for (size_t i = 0; i < candidates.size(); ++i) {
    if (suppressed[i]) continue;
    kept.push_back(candidates[i]);
    for (size_t j = i + 1; j < candidates.size(); ++j) {
      if (!suppressed[j] && computeIoU(candidates[i], candidates[j]) > nms_threshold) {
        suppressed[j] = true;
      }
    }
  }
  return kept;
}

void fillNormalizedFloatInput(
    const uint8_t* rgb_u8,
    int w,
    int h,
    bool nhwc,
    float mean,
    float std_val,
    std::vector<float>& dst_f32) {
  const size_t pixels = static_cast<size_t>(w) * h;
  dst_f32.resize(pixels * 3);
  if (nhwc) {
    for (size_t i = 0; i < pixels * 3; ++i) {
      dst_f32[i] = (static_cast<float>(rgb_u8[i]) - mean) / std_val;
    }
  } else {
    // NCHW
    float* r_plane = dst_f32.data();
    float* g_plane = dst_f32.data() + pixels;
    float* b_plane = dst_f32.data() + pixels * 2;
    for (size_t i = 0; i < pixels; ++i) {
      r_plane[i] = (static_cast<float>(rgb_u8[i * 3 + 0]) - mean) / std_val;
      g_plane[i] = (static_cast<float>(rgb_u8[i * 3 + 1]) - mean) / std_val;
      b_plane[i] = (static_cast<float>(rgb_u8[i * 3 + 2]) - mean) / std_val;
    }
  }
}

}  // namespace

void nv21ToRgb(const uint8_t* nv21, int width, int height, uint8_t* rgb_out) {
  const int frame_size = width * height;
  const uint8_t* vu_plane = nv21 + frame_size;

  for (int y = 0; y < height; ++y) {
    const uint8_t* y_row = nv21 + y * width;
    const uint8_t* vu_row = vu_plane + (y >> 1) * width;
    uint8_t* dst = rgb_out + y * width * 3;

    for (int x = 0; x < width; ++x) {
      const int yv = static_cast<int>(y_row[x]);
      const int uv_idx = (x & ~1);
      const int v = static_cast<int>(vu_row[uv_idx]) - 128;
      const int u = static_cast<int>(vu_row[uv_idx + 1]) - 128;

      const int r = yv + ((1436 * v) >> 10);
      const int g = yv - ((352 * u + 731 * v) >> 10);
      const int b = yv + ((1815 * u) >> 10);

      dst[x * 3 + 0] = clampByte(r);
      dst[x * 3 + 1] = clampByte(g);
      dst[x * 3 + 2] = clampByte(b);
    }
  }
}

float computeNv21ChromaSaturation(const uint8_t* nv21, int width, int height) {
  const int frame_size = width * height;
  const int uv_bytes = frame_size / 2;
  const uint8_t* uv = nv21 + frame_size;
  double sum_dev = 0.0;
  int count = 0;
  // Subsample by 8 bytes for ultra-fast saturation probe
  for (int i = 0; i + 1 < uv_bytes; i += 8) {
    sum_dev += std::abs(static_cast<int>(uv[i]) - 128);
    sum_dev += std::abs(static_cast<int>(uv[i + 1]) - 128);
    count += 2;
  }
  return count > 0 ? static_cast<float>(sum_dev / count) : 0.0f;
}

IrRoiMetrics computeIrRoiMetrics(
    const uint8_t* nv21,
    int width,
    int height,
    float x1,
    float y1,
    float x2,
    float y2) {
  IrRoiMetrics m{};
  const int ix1 = std::clamp(static_cast<int>(x1), 0, width - 1);
  const int iy1 = std::clamp(static_cast<int>(y1), 0, height - 1);
  const int ix2 = std::clamp(static_cast<int>(x2), ix1 + 1, width);
  const int iy2 = std::clamp(static_cast<int>(y2), iy1 + 1, height);

  double sum = 0.0;
  double sum_sq = 0.0;
  double edge_sum = 0.0;
  int count = 0;
  int edge_count = 0;

  for (int y = iy1; y < iy2; y += 2) {
    const uint8_t* row = nv21 + y * width;
    for (int x = ix1; x < ix2; x += 2) {
      const double v = static_cast<double>(row[x]);
      sum += v;
      sum_sq += v * v;
      count++;
      if (x + 2 < ix2 && y + 2 < iy2) {
        const double gx = std::abs(static_cast<double>(row[x + 2]) - v);
        const double gy = std::abs(static_cast<double>(nv21[(y + 2) * width + x]) - v);
        edge_sum += gx + gy;
        edge_count++;
      }
    }
  }

  if (count > 0) {
    const double mean = sum / count;
    const double variance = std::max(0.0, sum_sq / count - mean * mean);
    m.mean_luma = static_cast<float>(mean);
    m.std_luma = static_cast<float>(std::sqrt(variance));
  }
  if (edge_count > 0) {
    m.edge_energy = static_cast<float>(edge_sum / edge_count);
  }
  return m;
}

// ============================= RknnScrfdDetector =============================

RknnScrfdDetector::~RknnScrfdDetector() {
  release();
}

bool RknnScrfdDetector::init(const std::string& model_path, rknn_core_mask core_mask) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (initialized_) {
    rknn_destroy(ctx_);
    ctx_ = 0;
    initialized_ = false;
  }

  std::vector<uint8_t> model_data;
  if (!readFileBytes(model_path, model_data)) {
    return false;
  }

  int ret = rknn_init(&ctx_, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr);
  if (ret != RKNN_SUCC) {
    LOGE("rknn_init failed for detector (%s): ret=%d", model_path.c_str(), ret);
    return false;
  }

  ret = rknn_set_core_mask(ctx_, core_mask);
  if (ret != RKNN_SUCC) {
    LOGW("rknn_set_core_mask(%d) returned %d, continuing with default", core_mask, ret);
  }

  ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
  if (ret != RKNN_SUCC || io_num_.n_input < 1 || io_num_.n_output < 9) {
    LOGE("Unexpected detector IO num: in=%u out=%u ret=%d", io_num_.n_input, io_num_.n_output, ret);
    rknn_destroy(ctx_);
    ctx_ = 0;
    return false;
  }

  input_attrs_.resize(io_num_.n_input);
  for (uint32_t i = 0; i < io_num_.n_input; ++i) {
    std::memset(&input_attrs_[i], 0, sizeof(rknn_tensor_attr));
    input_attrs_[i].index = i;
    rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr));
  }

  output_attrs_.resize(io_num_.n_output);
  for (uint32_t i = 0; i < io_num_.n_output; ++i) {
    std::memset(&output_attrs_[i], 0, sizeof(rknn_tensor_attr));
    output_attrs_[i].index = i;
    rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
  }

  parseInputDims(input_attrs_[0], info_);
  logModelAttrs("SCRFD", ctx_, input_attrs_, output_attrs_, info_);

  // Map SCRFD multi-stride outputs (strides 8, 16, 32) by exact (num_anchors, channel_dim) shape
  stride_heads_.clear();
  const int strides[3] = {8, 16, 32};
  for (int stride : strides) {
    const int fm_w = info_.input_w / stride;
    const int fm_h = info_.input_h / stride;
    const int num_anchors = fm_w * fm_h * kAnchorsPerCell;

    StrideHeadMapping m{};
    m.stride = stride;
    m.num_anchors = num_anchors;

    for (uint32_t idx = 0; idx < io_num_.n_output; ++idx) {
      const auto& a = output_attrs_[idx];
      // Support both 2D [N, C] and 3D [1, N, C] output layouts
      uint32_t anchors_dim = 0;
      uint32_t ch_dim = 0;
      if (a.n_dims == 2) {
        anchors_dim = a.dims[0];
        ch_dim = a.dims[1];
      } else if (a.n_dims == 3) {
        anchors_dim = a.dims[1];
        ch_dim = a.dims[2];
      } else {
        continue;
      }

      if (anchors_dim != static_cast<uint32_t>(num_anchors)) continue;
      if (ch_dim == 1 && m.score_idx == -1) {
        m.score_idx = static_cast<int>(idx);
      } else if (ch_dim == 4 && m.bbox_idx == -1) {
        m.bbox_idx = static_cast<int>(idx);
      } else if (ch_dim == 10 && m.kps_idx == -1) {
        m.kps_idx = static_cast<int>(idx);
      }
    }
    if (m.score_idx >= 0 && m.bbox_idx >= 0 && m.kps_idx >= 0) {
      LOGI("[SCRFD] Mapped stride=%d -> score=%d bbox=%d kps=%d (anchors=%d)",
           stride, m.score_idx, m.bbox_idx, m.kps_idx, num_anchors);
      stride_heads_.push_back(m);
    } else {
      LOGW("[SCRFD] Incomplete head mapping for stride=%d (score=%d bbox=%d kps=%d)",
           stride, m.score_idx, m.bbox_idx, m.kps_idx);
    }
  }

  if (stride_heads_.empty()) {
    LOGE("[SCRFD] Failed to map any SCRFD output heads");
    rknn_destroy(ctx_);
    ctx_ = 0;
    return false;
  }

  letterbox_u8_.resize(static_cast<size_t>(info_.input_w) * info_.input_h * 3);
  initialized_ = true;
  return true;
}

void RknnScrfdDetector::release() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (initialized_) {
    rknn_destroy(ctx_);
    ctx_ = 0;
    initialized_ = false;
  }
}

std::vector<RknnFaceBox> RknnScrfdDetector::detectNv21(
    const uint8_t* nv21,
    int width,
    int height,
    float score_threshold,
    float nms_threshold) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!initialized_ || nv21 == nullptr || width <= 0 || height <= 0) {
    return {};
  }

  rgb_scratch_.resize(static_cast<size_t>(width) * height * 3);
  nv21ToRgb(nv21, width, height, rgb_scratch_.data());

  const float scale = letterboxRgb(
      rgb_scratch_.data(), width, height,
      letterbox_u8_.data(), info_.input_w, info_.input_h);

  rknn_input inputs[1]{};
  inputs[0].index = 0;
  inputs[0].pass_through = 0;

  if (info_.model_normalizes_input || info_.input_type == RKNN_TENSOR_UINT8 || info_.input_type == RKNN_TENSOR_INT8) {
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = letterbox_u8_.data();
    inputs[0].size = static_cast<uint32_t>(letterbox_u8_.size());
  } else {
    fillNormalizedFloatInput(
        letterbox_u8_.data(), info_.input_w, info_.input_h,
        info_.input_nhwc, 127.5f, 128.0f, letterbox_f32_);
    inputs[0].type = RKNN_TENSOR_FLOAT32;
    inputs[0].fmt = info_.input_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;
    inputs[0].buf = letterbox_f32_.data();
    inputs[0].size = static_cast<uint32_t>(letterbox_f32_.size() * sizeof(float));
  }

  int ret = rknn_inputs_set(ctx_, 1, inputs);
  if (ret != RKNN_SUCC) {
    LOGE("[SCRFD] rknn_inputs_set failed: %d", ret);
    return {};
  }

  ret = rknn_run(ctx_, nullptr);
  if (ret != RKNN_SUCC) {
    LOGE("[SCRFD] rknn_run failed: %d", ret);
    return {};
  }

  std::vector<rknn_output> outputs(io_num_.n_output);
  for (uint32_t i = 0; i < io_num_.n_output; ++i) {
    std::memset(&outputs[i], 0, sizeof(rknn_output));
    outputs[i].index = i;
    outputs[i].want_float = 1;
  }

  ret = rknn_outputs_get(ctx_, io_num_.n_output, outputs.data(), nullptr);
  if (ret != RKNN_SUCC) {
    LOGE("[SCRFD] rknn_outputs_get failed: %d", ret);
    return {};
  }

  std::vector<RknnFaceBox> candidates;
  const float inv_scale = 1.0f / scale;

  for (const auto& head : stride_heads_) {
    const float* scores = static_cast<const float*>(outputs[head.score_idx].buf);
    const float* bboxes = static_cast<const float*>(outputs[head.bbox_idx].buf);
    const float* kps = static_cast<const float*>(outputs[head.kps_idx].buf);

    const int fm_w = info_.input_w / head.stride;
    const int fm_h = info_.input_h / head.stride;
    const float stride_f = static_cast<float>(head.stride);

    int anchor_idx = 0;
    for (int y = 0; y < fm_h; ++y) {
      const float cy = static_cast<float>(y) * stride_f;
      for (int x = 0; x < fm_w; ++x) {
        const float cx = static_cast<float>(x) * stride_f;
        for (int a = 0; a < kAnchorsPerCell; ++a, ++anchor_idx) {
          const float score = scores[anchor_idx];
          if (score < score_threshold) continue;

          const float* b = bboxes + anchor_idx * 4;
          const float* k = kps + anchor_idx * 10;

          RknnFaceBox box{};
          box.score = score;
          box.x1 = std::clamp((cx - b[0] * stride_f) * inv_scale, 0.0f, static_cast<float>(width));
          box.y1 = std::clamp((cy - b[1] * stride_f) * inv_scale, 0.0f, static_cast<float>(height));
          box.x2 = std::clamp((cx + b[2] * stride_f) * inv_scale, 0.0f, static_cast<float>(width));
          box.y2 = std::clamp((cy + b[3] * stride_f) * inv_scale, 0.0f, static_cast<float>(height));

          if (box.x2 - box.x1 < 12.0f || box.y2 - box.y1 < 12.0f) continue;

          for (int p = 0; p < 5; ++p) {
            box.kps[p * 2 + 0] = std::clamp((cx + k[p * 2 + 0] * stride_f) * inv_scale, 0.0f, static_cast<float>(width));
            box.kps[p * 2 + 1] = std::clamp((cy + k[p * 2 + 1] * stride_f) * inv_scale, 0.0f, static_cast<float>(height));
          }
          candidates.push_back(box);
        }
      }
    }
  }

  rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
  return applyNms(candidates, nms_threshold);
}

// ============================= RknnArcFaceRecognizer =============================

RknnArcFaceRecognizer::~RknnArcFaceRecognizer() {
  release();
}

bool RknnArcFaceRecognizer::init(const std::string& model_path, rknn_core_mask core_mask) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (initialized_) {
    rknn_destroy(ctx_);
    ctx_ = 0;
    initialized_ = false;
  }

  std::vector<uint8_t> model_data;
  if (!readFileBytes(model_path, model_data)) {
    return false;
  }

  int ret = rknn_init(&ctx_, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr);
  if (ret != RKNN_SUCC) {
    LOGE("rknn_init failed for recognizer (%s): ret=%d", model_path.c_str(), ret);
    return false;
  }

  ret = rknn_set_core_mask(ctx_, core_mask);
  if (ret != RKNN_SUCC) {
    LOGW("rknn_set_core_mask(%d) returned %d for recognizer", core_mask, ret);
  }

  ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
  if (ret != RKNN_SUCC || io_num_.n_input < 1 || io_num_.n_output < 1) {
    LOGE("Unexpected recognizer IO num: in=%u out=%u ret=%d", io_num_.n_input, io_num_.n_output, ret);
    rknn_destroy(ctx_);
    ctx_ = 0;
    return false;
  }

  input_attrs_.resize(io_num_.n_input);
  for (uint32_t i = 0; i < io_num_.n_input; ++i) {
    std::memset(&input_attrs_[i], 0, sizeof(rknn_tensor_attr));
    input_attrs_[i].index = i;
    rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr));
  }

  output_attrs_.resize(io_num_.n_output);
  for (uint32_t i = 0; i < io_num_.n_output; ++i) {
    std::memset(&output_attrs_[i], 0, sizeof(rknn_tensor_attr));
    output_attrs_[i].index = i;
    rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
  }

  parseInputDims(input_attrs_[0], info_);
  logModelAttrs("ArcFace", ctx_, input_attrs_, output_attrs_, info_);

  embedding_dim_ = static_cast<int>(output_attrs_[0].n_elems);
  aligned_rgb_u8_.resize(kAlignedSize * kAlignedSize * 3);
  initialized_ = true;
  return true;
}

void RknnArcFaceRecognizer::release() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (initialized_) {
    rknn_destroy(ctx_);
    ctx_ = 0;
    initialized_ = false;
  }
}

bool RknnArcFaceRecognizer::extractEmbeddingNv21(
    const uint8_t* nv21,
    int width,
    int height,
    const float kps[10],
    std::vector<float>& out_embedding,
    std::vector<uint8_t>* out_aligned_rgb) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!initialized_ || nv21 == nullptr || width <= 0 || height <= 0) {
    return false;
  }

  rgb_scratch_.resize(static_cast<size_t>(width) * height * 3);
  nv21ToRgb(nv21, width, height, rgb_scratch_.data());

  alignFace5Points(rgb_scratch_.data(), width, height, kps, aligned_rgb_u8_.data());
  if (out_aligned_rgb != nullptr) {
    *out_aligned_rgb = aligned_rgb_u8_;
  }

  rknn_input inputs[1]{};
  inputs[0].index = 0;
  inputs[0].pass_through = 0;

  if (info_.model_normalizes_input || info_.input_type == RKNN_TENSOR_UINT8 || info_.input_type == RKNN_TENSOR_INT8) {
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = aligned_rgb_u8_.data();
    inputs[0].size = static_cast<uint32_t>(aligned_rgb_u8_.size());
  } else {
    fillNormalizedFloatInput(
        aligned_rgb_u8_.data(), kAlignedSize, kAlignedSize,
        info_.input_nhwc, 127.5f, 127.5f, aligned_f32_);
    inputs[0].type = RKNN_TENSOR_FLOAT32;
    inputs[0].fmt = info_.input_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;
    inputs[0].buf = aligned_f32_.data();
    inputs[0].size = static_cast<uint32_t>(aligned_f32_.size() * sizeof(float));
  }

  int ret = rknn_inputs_set(ctx_, 1, inputs);
  if (ret != RKNN_SUCC) {
    LOGE("[ArcFace] rknn_inputs_set failed: %d", ret);
    return false;
  }

  ret = rknn_run(ctx_, nullptr);
  if (ret != RKNN_SUCC) {
    LOGE("[ArcFace] rknn_run failed: %d", ret);
    return false;
  }

  rknn_output outputs[1]{};
  outputs[0].index = 0;
  outputs[0].want_float = 1;
  ret = rknn_outputs_get(ctx_, 1, outputs, nullptr);
  if (ret != RKNN_SUCC) {
    LOGE("[ArcFace] rknn_outputs_get failed: %d", ret);
    return false;
  }

  const float* raw = static_cast<const float*>(outputs[0].buf);
  const int dim = embedding_dim_;
  out_embedding.resize(static_cast<size_t>(dim));

  double norm_sq = 0.0;
  for (int i = 0; i < dim; ++i) {
    const double v = static_cast<double>(raw[i]);
    norm_sq += v * v;
  }
  const float inv_norm = norm_sq > 1e-12 ? static_cast<float>(1.0 / std::sqrt(norm_sq)) : 1.0f;
  for (int i = 0; i < dim; ++i) {
    out_embedding[i] = raw[i] * inv_norm;
  }

  rknn_outputs_release(ctx_, 1, outputs);
  return true;
}

}  // namespace dualcam
