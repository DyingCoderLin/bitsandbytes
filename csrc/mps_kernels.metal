#include <metal_stdlib>
using namespace metal;

#define HLF_MAX 65504
#define TH 1024
#define NUM 4
#define NUM_BLOCK 4096

template<bool STOCHASTIC>
static unsigned char quantize_scalar(
  float rand,
  device float* code,
  float x)
{
    int pivot = 127;
    int upper_pivot = 255;
    int lower_pivot = 0;

    float lower = -1.0f;
    float upper = 1.0f;

    float val = code[pivot];
    // i>>=1 = {32, 16, 8, 4, 2, 1}
    for(int i = 64; i > 0; i>>=1)
    {
        if(x > val)
        {
            lower_pivot = pivot;
            lower = val;
            pivot+=i;
        }
        else
        {
            upper_pivot = pivot;
            upper = val;
            pivot-=i;
        }
        val = code[pivot];
    }

    if(upper_pivot == 255)
        upper = code[upper_pivot];
    if(lower_pivot == 0)
        lower = code[lower_pivot];

    if(!STOCHASTIC)
    {
      if(x > val)
      {
        float midpoint = (upper+val)*0.5f;
        if(x > midpoint)
        {
          return upper_pivot;
        }
        else
          return pivot;
      }
      else
      {
        float midpoint = (lower+val)*0.5f;
        if(x < midpoint)
          return lower_pivot;
        else
          return pivot;
      }
    }
    else
    {
      if(x > val)
      {
        float dist_to_upper = fabs(upper-x);
        float dist_full = upper-val;
        if(rand >= dist_to_upper/dist_full) return upper_pivot;
        else return pivot;
      }
      else
      {
        float dist_to_lower = fabs(lower-x);
        float dist_full = val-lower;
        if(rand >= dist_to_lower/dist_full) return lower_pivot;
        else return pivot;
      }
    }
}

kernel void quantize(device float* code [[buffer(0)]],
                      device float* A [[buffer(1)]],
                      device uchar* out [[buffer(2)]],
                      constant uint& n [[buffer(3)]],
                      uint id [[thread_position_in_grid]]) {
  const uint n_full = (NUM_BLOCK * (n / NUM_BLOCK)) + (n % NUM_BLOCK == 0 ? 0 : NUM_BLOCK);
  uint valid_items = (id / NUM_BLOCK + 1 == (n + NUM_BLOCK - 1) / NUM_BLOCK) ? n - (id / NUM_BLOCK * NUM_BLOCK) : NUM_BLOCK;
  const uint base_idx = (id / NUM_BLOCK * NUM_BLOCK);

  float vals[NUM];
  uchar qvals[NUM];

  for (uint i = base_idx; i < n_full; i += ((n + NUM_BLOCK - 1) / NUM_BLOCK) * NUM_BLOCK) {
    valid_items = n - i > NUM_BLOCK ? NUM_BLOCK : n - i;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0; j < valid_items; j++) {
      vals[j] = A[i + j];
    }

    for (uint j = 0; j < valid_items; j++) {
      qvals[j] = quantize_scalar<false>(0.0f, code, vals[j]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0; j < valid_items; j++) {
      out[i + j] = qvals[j];
    }
  }
}

// Dequantization kernel - converts uint8 back to float using blockwise scaling
// Parameter order must match the C++ code:
// [0]: code (unused but passed), [1]: A, [2]: absmax, [3]: out, [4]: blocksize, [5]: n

kernel void dequantize(constant float* code [[buffer(0)]],        // unused but must match C++ parameter order
                       constant uchar* A [[buffer(1)]],           // quantized input data
                       constant float* absmax [[buffer(2)]],      // per-block scaling factors
                       device float* out [[buffer(3)]],           // output buffer
                       constant long& blocksize [[buffer(4)]],    // block size
                       constant long& n [[buffer(5)]],            // total number of elements
                       uint tid [[thread_position_in_grid]]) {

    if (tid >= n) return;

    // Calculate which block this thread belongs to
    long block = tid / blocksize;

    // Bounds check for absmax array
    long total_blocks = (n + blocksize - 1) / blocksize;
    if (block >= total_blocks) return;

    float scale = absmax[block];

    // Dequantize using the same formula as CPU implementation:
    // normalized = (A[i] - 128.0) / 127.0
    // out[i] = normalized * scale
    float normalized = ((float)A[tid] - 128.0f) / 127.0f;
    out[tid] = normalized * scale;
}