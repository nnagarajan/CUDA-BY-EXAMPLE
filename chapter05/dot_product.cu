// Section 5.3.1 — Dot Product
// Computes the dot product of two vectors using shared memory and a parallel
// reduction within each block. Each block produces a partial sum, and the CPU
// sums those partials into the final result.
//
// Key concepts:
//   - __shared__ memory: per-block memory shared by all threads in the block
//   - __syncthreads(): ensures all threads in a block reach this point before
//     any thread proceeds past it
//   - Parallel reduction: each iteration halves the number of active threads,
//     summing pairs of elements in shared memory
//   - Grid-stride loop handles vectors larger than one block
//   - Reduction produces fewer output elements than input => "reduction" operation

#include "../common/book.h"

#define imin(a, b) (a < b ? a : b)

const int N = 33 * 1024;
const int threadsPerBlock = 256;
const int blocksPerGrid =
    imin(32, (N + threadsPerBlock - 1) / threadsPerBlock);

__global__ void dot(float *a, float *b, float *c) {
    __shared__ float cache[threadsPerBlock];

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;

    float temp = 0;
    // grid-stride loop: each thread may process multiple elements
    while (tid < N) {
        temp += a[tid] * b[tid];
        tid += blockDim.x * gridDim.x;
    }

    // store thread's partial sum in shared memory cache
    cache[cacheIndex] = temp;

    // ensure all threads have written to cache before we read
    __syncthreads();

    // parallel reduction in shared memory
    // each iteration halves the number of active threads
    int i = blockDim.x / 2;
    while (i != 0) {
        if (cacheIndex < i)
            cache[cacheIndex] += cache[cacheIndex + i];
        __syncthreads();
        i /= 2;
    }

    // thread 0 writes the block's partial sum to global memory
    if (cacheIndex == 0)
        c[blockIdx.x] = cache[0];
}

int main(void) {
    float *a, *b, c, *partial_c;
    float *dev_a, *dev_b, *dev_partial_c;

    // allocate memory on the CPU side
    a = (float *)malloc(N * sizeof(float));
    b = (float *)malloc(N * sizeof(float));
    partial_c = (float *)malloc(blocksPerGrid * sizeof(float));

    // allocate the memory on the GPU
    HANDLE_ERROR(cudaMalloc((void **)&dev_a, N * sizeof(float)));
    HANDLE_ERROR(cudaMalloc((void **)&dev_b, N * sizeof(float)));
    HANDLE_ERROR(cudaMalloc((void **)&dev_partial_c, blocksPerGrid * sizeof(float)));

    // fill in the host memory with data
    for (int i = 0; i < N; i++) {
        a[i] = i;
        b[i] = i * 2;
    }

    // copy the arrays 'a' and 'b' to the GPU
    HANDLE_ERROR(cudaMemcpy(dev_a, a, N * sizeof(float), cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemcpy(dev_b, b, N * sizeof(float), cudaMemcpyHostToDevice));

    // launch kernel: each block computes a partial dot product
    dot<<<blocksPerGrid, threadsPerBlock>>>(dev_a, dev_b, dev_partial_c);

    // copy the partial sums back from the GPU to the CPU
    HANDLE_ERROR(cudaMemcpy(partial_c, dev_partial_c, blocksPerGrid * sizeof(float),
                            cudaMemcpyDeviceToHost));

    // finish up on the CPU side — sum all partial results
    c = 0;
    for (int i = 0; i < blocksPerGrid; i++) {
        c += partial_c[i];
    }

    // verify: dot(a, b) where b[i] = 2*a[i] = 2 * sum(i*i for i=0..N-1)
    // sum of squares formula: (N-1)*N*(2N-1)/6
    #define sum_squares(x) (x * (x + 1) * (2 * x + 1) / 6)
    printf("Does GPU value %.6g = %.6g?\n", c, 2 * sum_squares((float)(N - 1)));

    // free memory on the GPU side
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_partial_c);

    // free memory on the CPU side
    free(a);
    free(b);
    free(partial_c);

    return 0;
}
