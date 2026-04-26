# CUDA by Example

Adapted examples from *CUDA by Example: An Introduction to General-Purpose GPU Programming* (Jason Sanders & Edward Kandrot).

## Table of Contents

| Chapter | Topic | Directory |
|---------|-------|-----------|
| 3 | Introduction to CUDA Programming | [chapter03](chapter03/) |
| 4 | Parallel Programming Patterns | [chapter04](chapter04/) |
| 5 | Thread Cooperation | [chapter05](chapter05/) |

## Build

```bash
make -C chapter03
make -C chapter04
make -C chapter05
```

Or build all at once:

```bash
for d in chapter*/; do make -C "$d"; done
```

## Chapter Summaries

### Chapter 3 — Introduction to CUDA Programming

Fundamentals of writing and launching CUDA kernels.

| Example | Description |
|---------|-------------|
| `hello_world` | Host-only program — baseline before GPU code |
| `kernel_call` | First `__global__` kernel with `<<<1,1>>>` launch |
| `passing_params` | Passing parameters, `cudaMalloc`/`cudaFree`, `cudaMemcpy` |
| `query_devices` | Query all CUDA devices and print properties |
| `use_device_props` | Select GPU by compute capability (`cudaChooseDevice`) |
| `tensor_core_wmma` | Tensor Core matrix multiply using WMMA API (FP16 → FP32) |

### Chapter 4 — Parallel Programming Patterns

Block-based parallelism and data-parallel patterns.

| Example | Description |
|---------|-------------|
| `vec_add_gpu` | Vector addition using one block per element (`blockIdx.x`) |
| `vec_add_cpu` | Reference CPU implementation for comparison |
| `julia_gpu` | GPU-accelerated Julia set rendering |
| `julia_cpu` | Reference CPU Julia set renderer |

### Chapter 5 — Thread Cooperation

Thread hierarchy, shared memory, and synchronization.

| Example | Description |
|---------|-------------|
| `vector_sums` | Thread-based vector addition (`threadIdx.x`) |
| `long_vector` | Grid-stride loop for arbitrarily long vectors |
| `gpu_ripple` | 2D thread/block indexing for sinusoidal ripple pattern |
| `dot_product` | Parallel reduction with `__shared__` memory |
| `shared_bitmap` | Shared memory bitmap demonstrating sync necessity |

See [chapter05/README.md](chapter05/) for detailed documentation.

## Common Utilities

| File | Purpose |
|------|---------|
| [common/book.h](common/book.h) | `HANDLE_ERROR` macro for CUDA error checking |
| [common/cpu_bitmap.h](common/cpu_bitmap.h) | Simple PPM bitmap class for CPU-side image output |

## Requirements

- NVIDIA GPU with CUDA compute capability 3.0+
- CUDA Toolkit 12.x
- `nvcc` compiler
- GCC (Linux) or MSVC (Windows)

## Output Files

Examples that generate images save `.ppm` files:

| Chapter | File |
|---------|------|
| 4 | `chapter04/julia_gpu.ppm`, `chapter04/julia_cpu.ppm` |
| 5 | `chapter05/gpu_ripple.ppm`, `chapter05/shared_bitmap.ppm` |

PPM files can be viewed with any image viewer or converted:

```bash
convert chapter05/gpu_ripple.ppm gpu_ripple.png   # ImageMagick
python3 -c "from PIL import Image; Image.open('chapter05/gpu_ripple.ppm').save('gpu_ripple.png')"
```

## References

- [CUDA by Example book PDF](ebook/cuda_by_example.book.pdf)
- [RTX Blackwell GPU Architecture](ebook/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf)
