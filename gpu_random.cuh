#ifndef GPU_RANDOM_CUH
#define GPU_RANDOM_CUH

/**
 * A fast, GPU thread-safe way to get random numbers.
 */

__device__ inline unsigned int gpu_hash_seed(unsigned int seed) {
    seed ^= seed >> 16;
    seed *= 0x7feb352d;
    seed ^= seed >> 15;
    seed *= 0x846ca68b;
    seed ^= seed >> 16;

    if (seed == 0u) {
        seed = 0x6D2B79F5u;
    }

    return seed;
}

__device__ inline unsigned int gpu_random_uint(unsigned int& seed) {
    // Xorshift32 requires a nonzero state.
    if (seed == 0u) {
        seed = 0x6D2B79F5u;
    }

    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;

    return seed;
}

__device__ inline float gpu_random_float(unsigned int& seed) {
    return static_cast<float>(gpu_random_uint(seed) >> 8) * (1.0f / 16777216.0f);
}

#endif