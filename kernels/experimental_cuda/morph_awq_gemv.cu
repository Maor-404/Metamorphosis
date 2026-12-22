// Experimental batch-1 fused INT4 AWQ dequantization + FP16 GEMV kernel.
//
// Weight layout:
//   w_packed_int4    [out_features, in_features / 8] row-major uint32_t.
//                    Each word packs 8 unsigned 4-bit weights:
//                      q_i = (packed >> (i * 4)) & 0xFu  (k = word_idx * 8 + i)
//   awq_scales_fp16  [out_features, num_groups] row-major __half.
//                    num_groups = (in_features + group_size - 1) / group_size.
//   awq_zeros_packed optional nullable [out_features, (num_groups + 7) / 8]
//                    row-major uint32_t. Each word packs 8 unsigned 4-bit zero
//                    points; when nullptr, symmetric zero-point 8.0f is used.
//   x_fp16           [in_features] __half input activation vector.
//   y_fp16           [out_features] __half output vector.
//
// Thread mapping:
//   One warp (32 lanes) computes one output row; each block runs 4 warps
//   (128 threads, 4 output rows per block). Lanes iterate strided over packed
//   weight words, dequantize in registers, accumulate in FP32, and reduce via
//   __shfl_down_sync.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockSize = kWarpSize * kWarpsPerBlock;
constexpr float kDefaultSymmetricZero = 8.0f;

__device__ __forceinline__ float load_awq_zero(
    const uint32_t* __restrict__ z_row,
    int group_idx) {
    if (z_row == nullptr) {
        return kDefaultSymmetricZero;
    }
    const uint32_t z_word = z_row[group_idx >> 3];
    const uint32_t z_nibble = (z_word >> ((group_idx & 7) * 4)) & 0xFu;
    return static_cast<float>(z_nibble);
}

}  // namespace

__global__ __launch_bounds__(kBlockSize) void morph_awq_gemv_f16_kernel(
    const __half* __restrict__ x_fp16,
    const uint32_t* __restrict__ w_packed_int4,
    const __half* __restrict__ awq_scales_fp16,
    const uint32_t* __restrict__ awq_zeros_packed,
    __half* __restrict__ y_fp16,
    int out_features,
    int in_features,
    int group_size) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & (kWarpSize - 1);
    const int warp_id = tid / kWarpSize;
    const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;

    // Warp-uniform exit: every lane in a warp shares the same row index, so
    // all active warps retain full participation in __shfl_down_sync below.
    if (row >= out_features) {
        return;
    }

    const int packed_cols = in_features / 8;
    const int num_groups = static_cast<int>(
        (static_cast<int64_t>(in_features) + group_size - 1) / group_size);
    const int packed_zero_cols = static_cast<int>(
        (static_cast<int64_t>(num_groups) + 7) / 8);

    const uint32_t* __restrict__ w_row =
        w_packed_int4 + static_cast<int64_t>(row) * packed_cols;
    const __half* __restrict__ s_row =
        awq_scales_fp16 + static_cast<int64_t>(row) * num_groups;
    const uint32_t* __restrict__ z_row =
        (awq_zeros_packed != nullptr)
            ? (awq_zeros_packed + static_cast<int64_t>(row) * packed_zero_cols)
            : nullptr;

    float acc = 0.0f;

    if ((group_size & 7) == 0) {
        // Fast path: group_size is a positive multiple of 8, so all 8 weights
        // packed in a uint32_t word share a single group index.
        const int group_words = group_size >> 3;
        for (int word_idx = lane_id; word_idx < packed_cols; word_idx += kWarpSize) {
            const uint32_t packed = w_row[word_idx];
            const int k_base = word_idx * 8;
            const int group_idx = word_idx / group_words;
            const float scale = __half2float(s_row[group_idx]);
            const float zero = load_awq_zero(z_row, group_idx);

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = k_base + i;
                if (k >= in_features) {
                    break;
                }
                const uint32_t q_nibble = (packed >> (i * 4)) & 0xFu;
                const float w_dequant = (static_cast<float>(q_nibble) - zero) * scale;
                const float x_val = __half2float(x_fp16[k]);
                acc += w_dequant * x_val;
            }
        }
    } else {
        // General path: handle arbitrary group_size > 0 where a packed word may
        // cross a quantization group boundary.
        for (int word_idx = lane_id; word_idx < packed_cols; word_idx += kWarpSize) {
            const uint32_t packed = w_row[word_idx];
            const int k_base = word_idx * 8;
            int cached_group = -1;
            float scale = 0.0f;
            float zero = kDefaultSymmetricZero;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = k_base + i;
                if (k >= in_features) {
                    break;
                }
                const int group_idx = k / group_size;
                if (group_idx != cached_group) {
                    cached_group = group_idx;
                    scale = __half2float(s_row[group_idx]);
                    zero = load_awq_zero(z_row, group_idx);
                }
                const uint32_t q_nibble = (packed >> (i * 4)) & 0xFu;
                const float w_dequant = (static_cast<float>(q_nibble) - zero) * scale;
                const float x_val = __half2float(x_fp16[k]);
                acc += w_dequant * x_val;
            }
        }
    }

#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (lane_id == 0) {
        y_fp16[row] = __float2half_rn(acc);
    }
}

extern "C" int morph_awq_gemv_f16(
    const void* x_fp16,
    const uint32_t* w_packed_int4,
    const void* awq_scales_fp16,
    const uint32_t* awq_zeros_packed,
    void* y_fp16,
    int out_features,
    int in_features,
    int group_size,
    void* stream) {
    if (x_fp16 == nullptr ||
        w_packed_int4 == nullptr ||
        awq_scales_fp16 == nullptr ||
        y_fp16 == nullptr) {
        return -1;
    }
    if (out_features <= 0 || in_features <= 0 || group_size <= 0) {
        return -1;
    }
    if ((in_features % 8) != 0) {
        return -1;
    }

    const unsigned int grid_x = static_cast<unsigned int>(
        (static_cast<int64_t>(out_features) + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const dim3 grid(grid_x, 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kBlockSize), 1u, 1u);
    const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    morph_awq_gemv_f16_kernel<<<grid, block, 0, cuda_stream>>>(
        reinterpret_cast<const __half*>(x_fp16),
        w_packed_int4,
        reinterpret_cast<const __half*>(awq_scales_fp16),
        awq_zeros_packed,
        reinterpret_cast<__half*>(y_fp16),
        out_features,
        in_features,
        group_size);

    return static_cast<int>(cudaGetLastError());
}
