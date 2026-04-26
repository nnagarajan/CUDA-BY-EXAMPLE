// Section 5.2.2 — GPU Ripple Using Threads
// Demonstrates 2D thread/block indexing to generate a time-varying sinusoidal
// ripple pattern. Each thread computes one pixel (x, y) in the output image.
//
// Key concepts:
//   - 2D grid of blocks and 2D blocks of threads: dim3 blocks(DIM/16, DIM/16), dim3 threads(16, 16)
//   - Each thread maps to a unique (x, y) pixel position
//   - Linear offset computed from 2D coordinates for writing to the pixel buffer

#include "../common/book.h"
#include "../common/cpu_bitmap.h"

#define DIM 1024

__global__ void kernel(unsigned char *ptr, int ticks) {
    // map from threadIdx/BlockIdx to pixel position
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int offset = x + y * blockDim.x * gridDim.x;

    // now calculate the value at that position
    float fx = x - DIM / 2.0f;
    float fy = y - DIM / 2.0f;
    float d = sqrtf(fx * fx + fy * fy);

    unsigned char grey = (unsigned char)(128.0f + 127.0f *
                               cosf(d / 10.0f - ticks / 7.0f) /
                               (d / 10.0f + 1.0f));

    ptr[offset * 4 + 0] = grey;
    ptr[offset * 4 + 1] = grey;
    ptr[offset * 4 + 2] = grey;
    ptr[offset * 4 + 3] = 255;
}

int main(void) {
    CPUBitmap bitmap(DIM, DIM);
    unsigned char *dev_bitmap;

    HANDLE_ERROR(cudaMalloc((void **)&dev_bitmap, bitmap.image_size()));

    // launch 2D grid of 2D blocks: one thread per pixel
    dim3 blocks(DIM / 16, DIM / 16);
    dim3 threads(16, 16);

    // use a fixed tick value for a single frame
    kernel<<<blocks, threads>>>(dev_bitmap, 0);

    HANDLE_ERROR(cudaMemcpy(bitmap.get_ptr(), dev_bitmap, bitmap.image_size(),
                            cudaMemcpyDeviceToHost));

    bitmap.display_and_exit("gpu_ripple.ppm");

    cudaFree(dev_bitmap);

    return 0;
}
