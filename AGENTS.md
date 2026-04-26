# AGENTS.md — CUDA by Example

## Build

Each chapter has its own Makefile. Build all:

```bash
for d in chapter*/; do make -C "$d"; done
```

Build a single chapter:

```bash
make -C chapter05
```

Clean:

```bash
make -C chapter05 clean
```

## Requirements

- `nvcc` (CUDA Toolkit 12.x) — **no CUDA GPU = no build**
- Each chapter's Makefile includes `-I../common`

## Shared utilities

| File | Purpose |
|------|---------|
| `common/book.h` | `HANDLE_ERROR(err)` macro for CUDA error checking |
| `common/cpu_bitmap.h` | Simple PPM bitmap writer (used by julia/gpu_ripple/shared_bitmap) |

All `.cu` files include headers as `../common/book.h` (relative to chapter dir).

## Output files

Some examples write `.ppm` images — not gitignored (treat as generated artifacts). View or convert:

```bash
convert chapter05/gpu_ripple.ppm gpu_ripple.png
```

## Knowledge boundary

Formulate responses **only** from information available under the `ebook/` directory. Do not infer, guess, or fabricate CUDA API details, hardware specs, or book content not present in the local PDFs. If something is not in the ebooks, say so.

## PDF references

| File | Content |
|------|---------|
| `ebook/cuda_by_example.book.pdf` | CUDA by Example book |
| `ebook/cuda-programming-guide-13x.pdf` | CUDA Programming Guide (v13.x) |
| `ebook/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf` | RTX Blackwell GPU specs |
