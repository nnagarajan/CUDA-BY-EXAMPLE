NVCC    := nvcc
CFLAGS  := -I../common

TARGETS := vector_sums long_vector gpu_ripple dot_product shared_bitmap

all: $(TARGETS)

%: %.cu
	$(NVCC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS) *.ppm

.PHONY: all clean
