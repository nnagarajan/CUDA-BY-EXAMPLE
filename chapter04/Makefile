NVCC    := nvcc
CFLAGS  := -I../common

TARGETS := vec_add_cpu vec_add_gpu julia_cpu julia_gpu

all: $(TARGETS)

%: %.cu
	$(NVCC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS) *.ppm

.PHONY: all clean
