// Section 5.2.1 — GPU Sums of Arbitrarily Long Vectors
// Demonstrates the grid-stride loop pattern for handling vectors larger than
// maxThreadsPerBlock and larger than the maximum grid dimension (65,535 blocks).
//
// This is the key pattern for writing scalable CUDA kernels:
//   1. Each thread computes its unique global index: tid = threadIdx.x + blockIdx.x * blockDim.x
//   2. Each thread processes data in a loop, stepping by the total grid size: tid += blockDim.x * gridDim.x
//   3. A bounds check ensures threads don't access out-of-range data
//
// We use fixed launch dimensions (128 blocks x 128 threads) so the kernel works
// for any vector size, limited only by GPU memory.

#include "../common/book.h"

#define N (33 * 1024)

__global__ void add(int *a, int *b, int *c) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    // grid-stride loop: each thread handles multiple elements if needed
    while (tid < N) {
        c[tid] = a[tid] + b[tid];
        tid += blockDim.x * gridDim.x;
    }
}

int main(void) {
    int a[N], b[N], c[N];
    int *dev_a, *dev_b, *dev_c;

    // allocate memory on the GPU
    HANDLE_ERROR(cudaMalloc((void **)&dev_a, N * sizeof(int)));
    HANDLE_ERROR(cudaMalloc((void **)&dev_b, N * sizeof(int)));
    HANDLE_ERROR(cudaMalloc((void **)&dev_c, N * sizeof(int)));

    // fill the arrays 'a' and 'b' on the CPU
    for (int i = 0; i < N; i++) {
        a[i] = i;
        b[i] = i * i;
    }

    // copy the arrays 'a' and 'b' to the GPU
    HANDLE_ERROR(cudaMemcpy(dev_a, a, N * sizeof(int), cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemcpy(dev_b, b, N * sizeof(int), cudaMemcpyHostToDevice));

    // fixed launch: 128 blocks of 128 threads = 16,384 threads
    // grid-stride loop handles the remaining elements
    add<<<128, 128>>>(dev_a, dev_b, dev_c);

    // copy the array 'c' back from the GPU to the CPU
    HANDLE_ERROR(cudaMemcpy(c, dev_c, N * sizeof(int), cudaMemcpyDeviceToHost));

    // verify that the GPU did the work we requested
    bool success = true;
    for (int i = 0; i < N; i++) {
        if ((a[i] + b[i]) != c[i]) {
            printf("Error: %d + %d != %d\n", a[i], b[i], c[i]);
            success = false;
        }
    }
    if (success)
        printf("We did it!\n");

    // free the memory allocated on the GPU
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);

    return 0;
}
