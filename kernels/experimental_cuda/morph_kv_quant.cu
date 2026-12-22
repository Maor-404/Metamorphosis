// Experimental CUDA kernels for symmetric per-group FP16 <-> INT8/Q8_0
// KV-cache quantization and dequantization.
//
// Design notes:
// - Strictly opt-in via MORPH_EXPERIMENTAL_CUDA=1 (built separately by
//   kernels/experimental_cuda/build_cuda.py when nvcc is available).
// - Symmetric Q8_0 scheme per group of `group_size` elements:
//     scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f
//     q     = (scale > 0.0f) ? clamp(rintf(val / scale), -127.0f, 127.0f) : 0
//     val'  = __float2half_rn(static_cast<float>(q) * scale)
// - Stores one FP32 scale per group: num_groups = ceil(num_elements / group_size).
// - Uses one full warp (32 lanes) per group in the quantization kernel, with a
//   register-cached single-load fast path for group_size == 32 and a general
//   looping path for any other group_size > 0 (including non-multiples of 32
//   and tail groups).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr unsigned int kQuantThreadsPerBlock = static_cast<unsigned int>(kWarpSize * kWarpsPerBlock);
constexpr unsigned int kDequantThreadsPerBlock = 256u;
// Guaranteed CUDA maxGridSize[0] on compute capability 3.0+ (fits in signed 32-bit int too).
constexpr int64_t kMaxGridX = 2147483647LL;

// Overflow-safe ceiling division for strictly positive integers.
__host__ __device__ inline int64_t ceil_div_pos(int64_t numerator, int64_t denominator) {
    return (numerator - 1) / denominator + 1;
}

// Warp-wide max-abs reduction across all 32 active lanes (result valid on lane 0).
__device__ __forceinline__ float warp_reduce_max_abs(float val) {
    val = fmaxf(val, __shfl_down_sync(kFullWarpMask, val, 16u));
    val = fmaxf(val, __shfl_down_sync(kFullWarpMask, val, 8u));
    val = fmaxf(val, __shfl_down_sync(kFullWarpMask, val, 4u));
    val = fmaxf(val, __shfl_down_sync(kFullWarpMask, val, 2u));
    val = fmaxf(val, __shfl_down_sync(kFullWarpMask, val, 1u));
    return val;
}

// Converts an FP32 value to symmetric Q8_0 [-127, 127] using round-to-nearest-even.
__device__ __forceinline__ int8_t quantize_q8_scalar(float val, float scale) {
    if (!(scale > 0.0f)) {
        return static_cast<int8_t>(0);
    }
    const float rounded = rintf(val / scale);
    // Guard against NaN (e.g. from Inf/Inf or NaN input) before float-to-int cast.
    if (!(rounded == rounded)) {
        return static_cast<int8_t>(0);
    }
    const float clamped = fminf(fmaxf(rounded, -127.0f), 127.0f);
    return static_cast<int8_t>(clamped);
}

}  // namespace

__global__ void morph_kv_quantize_q8_f16_kernel(
    const __half* __restrict__ input_fp16,
    int8_t* __restrict__ output_q8,
    float* __restrict__ output_scales,
    int64_t num_elements,
    int group_size) {
    const int lane_id = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp_in_block = static_cast<int>(threadIdx.x) / kWarpSize;
    const int64_t group_size_i64 = static_cast<int64_t>(group_size);
    const int64_t num_groups = ceil_div_pos(num_elements, group_size_i64);
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;

    // Every lane in a warp observes the same group_idx, group_size, and valid_count,
    // ensuring all 32 lanes participate uniformly in the warp shuffle intrinsics.
    for (int64_t group_idx = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
         group_idx < num_groups;
         group_idx += grid_stride) {
        const int64_t group_start = group_idx * group_size_i64;
        const int64_t remaining = num_elements - group_start;
        const int64_t valid_count = (remaining < group_size_i64) ? remaining : group_size_i64;

        if (group_size == kWarpSize) {
            float val = 0.0f;
            float local_max = 0.0f;
            if (static_cast<int64_t>(lane_id) < valid_count) {
                val = __half2float(input_fp16[group_start + lane_id]);
                local_max = fabsf(val);
            }

            float max_abs = warp_reduce_max_abs(local_max);
            max_abs = __shfl_sync(kFullWarpMask, max_abs, 0);

            const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
            if (lane_id == 0) {
                output_scales[group_idx] = scale;
            }

            if (static_cast<int64_t>(lane_id) < valid_count) {
                output_q8[group_start + lane_id] = quantize_q8_scalar(val, scale);
            }
        } else {
            float local_max = 0.0f;
            for (int64_t i = lane_id; i < valid_count; i += kWarpSize) {
                const float val = __half2float(input_fp16[group_start + i]);
                local_max = fmaxf(local_max, fabsf(val));
            }

            float max_abs = warp_reduce_max_abs(local_max);
            max_abs = __shfl_sync(kFullWarpMask, max_abs, 0);

            const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
            if (lane_id == 0) {
                output_scales[group_idx] = scale;
            }

            for (int64_t i = lane_id; i < valid_count; i += kWarpSize) {
                const float val = __half2float(input_fp16[group_start + i]);
                output_q8[group_start + i] = quantize_q8_scalar(val, scale);
            }
        }
    }
}

__global__ void morph_kv_dequantize_q8_f16_kernel(
    const int8_t* __restrict__ input_q8,
    const float* __restrict__ input_scales,
    __half* __restrict__ output_fp16,
    int64_t num_elements,
    int group_size) {
    const int64_t group_size_i64 = static_cast<int64_t>(group_size);
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

    for (int64_t idx =
             static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
             static_cast<int64_t>(threadIdx.x);
         idx < num_elements;
         idx += grid_stride) {
        const int64_t group_idx =
            (group_size == kWarpSize) ? (idx >> 5) : (idx / group_size_i64);
        const float scale = input_scales[group_idx];
        const int8_t q = input_q8[idx];
        output_fp16[idx] = __float2half_rn(static_cast<float>(q) * scale);
    }
}

extern "C" int morph_kv_quantize_q8_f16(
    const void* input_fp16,
    int8_t* output_q8,
    float* output_scales,
    int64_t num_elements,
    int group_size,
    void* stream) {
    if (num_elements < 0 || group_size <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_elements == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (input_fp16 == nullptr || output_q8 == nullptr || output_scales == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int64_t num_groups = ceil_div_pos(num_elements, static_cast<int64_t>(group_size));
    const int64_t raw_blocks = ceil_div_pos(num_groups, kWarpsPerBlock);
    const unsigned int grid_x =
        static_cast<unsigned int>((raw_blocks < kMaxGridX) ? raw_blocks : kMaxGridX);

    const dim3 grid(grid_x);
    const dim3 block(kQuantThreadsPerBlock);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    morph_kv_quantize_q8_f16_kernel<<<grid, block, 0, cuda_stream>>>(
        static_cast<const __half*>(input_fp16),
        output_q8,
        output_scales,
        num_elements,
        group_size);

    return static_cast<int>(cudaGetLastError());
}

extern "C" int morph_kv_dequantize_q8_f16(
    const int8_t* input_q8,
    const float* input_scales,
    void* output_fp16,
    int64_t num_elements,
    int group_size,
    void* stream) {
    if (num_elements < 0 || group_size <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_elements == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (input_q8 == nullptr || input_scales == nullptr || output_fp16 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int64_t raw_blocks =
        ceil_div_pos(num_elements, static_cast<int64_t>(kDequantThreadsPerBlock));
    const unsigned int grid_x =
        static_cast<unsigned int>((raw_blocks < kMaxGridX) ? raw_blocks : kMaxGridX);

    const dim3 grid(grid_x);
    const dim3 block(kDequantThreadsPerBlock);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    morph_kv_dequantize_q8_f16_kernel<<<grid, block, 0, cuda_stream>>>(
        input_q8,
        input_scales,
        static_cast<__half*>(output_fp16),
        num_elements,
        group_size);

    return static_cast<int>(cudaGetLastError());
}
