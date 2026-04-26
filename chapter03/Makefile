NVCC     := nvcc
CFLAGS   := -I../common

TARGETS  := hello_world kernel_call passing_params query_devices use_device_props tensor_core_wmma

all: $(TARGETS)

%: %.cu
	$(NVCC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)

.PHONY: all clean
