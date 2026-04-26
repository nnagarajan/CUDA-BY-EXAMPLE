// Tensor Core matrix multiply using WMMA (Warp Matrix Multiply-Accumulate)
// Computes: C = A * B  where A(M×K), B(K×N), C(M×N)
//
// Key constraint: all 32 threads in a warp cooperate on one 16×16×16 tile.
// The WMMA API hides which thread holds which fragment element.
#include <stdio.h>
#include <mma.h>
#include "../common/book.h"

using namespace nvcuda::wmma;

// Tile size supported by Tensor Cores for FP16 input / FP32 accumulate
static const int M = 16, N = 16, K = 16;

// Each warp computes one 16×16 output tile.
// Grid/block are sized so that one warp = one tile.
__global__ void wmma_matmul(const __half *A, const __half *B, float *C,
                             int lda, int ldb, int ldc)
{
    // WMMA fragments — the Tensor Core's operand registers
    fragment<matrix_a, M, N, K, __half, row_major> frag_a;
    fragment<matrix_b, M, N, K, __half, col_major> frag_b;
    fragment<accumulator, M, N, K, float>           frag_c;

    fill_fragment(frag_c, 0.0f);   // zero the accumulator

    // Load A and B tiles from global memory into fragments
    // load_matrix_sync: all 32 threads in warp participate
    load_matrix_sync(frag_a, A, lda);
    load_matrix_sync(frag_b, B, ldb);

    // This single call dispatches to the Tensor Core unit — not CUDA cores
    mma_sync(frag_c, frag_a, frag_b, frag_c);

    // Store the 16×16 result tile back to global memory
    store_matrix_sync(C, frag_c, ldc, mem_row_major);
}

// Fill a half-precision matrix with a constant value on the host
void fill_half(half *m, float val, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++)
        m[i] = __float2half(val);
}

int main(void) {
    // A(16×16) = all 1.0,  B(16×16) = all 1.0
    // Expected C(16×16): each element = dot(row_a, col_b) = 16×(1×1) = 16.0
    const int bytes_half  = M * K * sizeof(half);
    const int bytes_float = M * N * sizeof(float);

    half  *h_A = (half *)malloc(bytes_half);
    half  *h_B = (half *)malloc(bytes_half);
    float *h_C = (float*)malloc(bytes_float);

    fill_half(h_A, 1.0f, M, K);
    fill_half(h_B, 1.0f, K, N);

    half  *d_A, *d_B;
    float *d_C;
    HANDLE_ERROR(cudaMalloc(&d_A, bytes_half));
    HANDLE_ERROR(cudaMalloc(&d_B, bytes_half));
    HANDLE_ERROR(cudaMalloc(&d_C, bytes_float));

    HANDLE_ERROR(cudaMemcpy(d_A, h_A, bytes_half,  cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemcpy(d_B, h_B, bytes_half,  cudaMemcpyHostToDevice));

    // 1 warp = 32 threads.  1 block = 1 warp.  1 block computes one 16×16 tile.
    dim3 block(32);
    dim3 grid(1);
    wmma_matmul<<<grid, block>>>(d_A, d_B, d_C, K, N, N);
    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaDeviceSynchronize());

    HANDLE_ERROR(cudaMemcpy(h_C, d_C, bytes_float, cudaMemcpyDeviceToHost));

    // Verify: every element should be 16.0
    bool ok = true;
    for (int i = 0; i < M * N; i++) {
        if (h_C[i] != 16.0f) { ok = false; break; }
    }
    printf("Tensor Core WMMA result: %s\n", ok ? "CORRECT (all 16.0)" : "WRONG");
    printf("C[0][0] = %.1f  (expected 16.0 = 16 x (1.0 * 1.0))\n", h_C[0]);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    return 0;
}
