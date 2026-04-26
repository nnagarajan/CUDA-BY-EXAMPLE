// Section 5.3.2 — Shared Memory Bitmap
// Demonstrates the necessity of __syncthreads() for correct shared memory access.
//
// Each thread writes a computed value to shared memory, then reads it back
// (with index transformation) to write to the output pixel. Without __syncthreads(),
// threads may read values that haven't been written yet, producing corrupted output.
//
// The pattern draws a grid of green spherical blobs using a 2D sinusoidal function.
// Each 16x16 block computes its portion of the pattern in shared memory.
//
// Key concepts:
//   - __shared__ 2D array: shared[threadIdx.x][threadIdx.y]
//   - __syncthreads() placed between write-to-shared and read-from-shared
//   - Without sync: race condition causes corrupted image
//   - With sync: correct sinusoidal blob pattern

#include "../common/book.h"
#include "../common/cpu_bitmap.h"

#define DIM 1024
#define PI 3.1415926535897932f

__global__ void kernel(unsigned char *ptr) {
    // each thread in a 16x16 block maps to one pixel
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int offset = x + y * blockDim.x * gridDim.x;

    // declare shared memory: one entry per thread in the block
    __shared__ float shared[16][16];

    // now calculate the value at that position
    const float period = 128.0f;

    shared[threadIdx.x][threadIdx.y] =
        255 * (sinf(x * 2.0f * PI / period) + 1.0f) *
              (sinf(y * 2.0f * PI / period) + 1.0f) / 4.0f;

    // synchronize: ensure all threads have written to shared[][]
    // before any thread reads from it
    __syncthreads();

    // store the values back out to the pixel, reversing the x/y order
    // to create the mirrored blob effect
    ptr[offset * 4 + 0] = 0;
    ptr[offset * 4 + 1] = (unsigned char)shared[15 - threadIdx.x][15 - threadIdx.y];
    ptr[offset * 4 + 2] = 0;
    ptr[offset * 4 + 3] = 255;
}

int main(void) {
    CPUBitmap bitmap(DIM, DIM);
    unsigned char *dev_bitmap;

    HANDLE_ERROR(cudaMalloc((void **)&dev_bitmap, bitmap.image_size()));

    dim3 blocks(DIM / 16, DIM / 16);
    dim3 threads(16, 16);

    kernel<<<blocks, threads>>>(dev_bitmap);

    HANDLE_ERROR(cudaMemcpy(bitmap.get_ptr(), dev_bitmap, bitmap.image_size(),
                            cudaMemcpyDeviceToHost));

    bitmap.display_and_exit("shared_bitmap.ppm");

    cudaFree(dev_bitmap);

    return 0;
}
