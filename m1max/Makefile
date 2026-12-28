# DeepSeek V4.1 Flash 1214 on an M1 Max with 64 GB: ds4-agent, ds4-server, ds4
CC ?= cc
COMMON := -O3 -mcpu=native -w -MMD -MP
CFLAGS := $(COMMON) -std=c99 -ffast-math
OBJCFLAGS := $(COMMON) -ffast-math -fobjc-arc
LDLIBS := -lm -pthread -framework Foundation -framework Metal -framework IOSurface -framework Accelerate
CORE := ds4_branch.o ds4.o ds4_image.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_metal.o \
        ds4_layer_pack.o ds4_engram.o ds4_help.o ds4_gpu_args.o

.PHONY: all clean
all: ds4-agent ds4-server ds4 hands

ds4-agent: ds4_agent.o ds4_kvstore.o $(CORE) | hands
ds4-server: ds4_server.o ds4_kvstore.o $(CORE)
ds4: ds4_cli.o $(CORE)
ds4-agent ds4-server ds4:
	$(CC) -Wl,-dead_strip -o $@ $^ $(LDLIBS)
hands: hands.c
	$(CC) -O2 -w -o $@ $<

ds4_help.o: ds4_help.c pack_options.inc ds4_metal.m ds4.c ds4_gpu.h Makefile renewal_profile.inc
	$(CC) $(CFLAGS) -DDS4_PACKED_SOURCE='"$(shell cat ds4_metal.m ds4.c ds4_gpu.h Makefile renewal_profile.inc | shasum -a 256 | cut -c1-64)"' -c -o $@ $<
# The rows of the n-gram table are checked bit by bit.
ds4_engram.o: CFLAGS := $(COMMON) -std=c99
ds4_metal.o: ds4_metal.m ds4_gpu.h Makefile renewal_profile.inc
	$(CC) $(OBJCFLAGS) -c -o $@ $<
clean:
	rm -f *.o *.d ds4-agent ds4-server ds4 hands
-include $(wildcard *.d)
