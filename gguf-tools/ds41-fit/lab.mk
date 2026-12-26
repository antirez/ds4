include Makefile
LAB = gguf-tools/ds41-fit
ds41_lab.o: ds4.c metal/trellis.h $(LAB)/capture.inc $(LAB)/rescale.h
	$(CC) $(CFLAGS) -DDS4_QUANT_LAB -c -o $@ $<
ds41_run.o: $(LAB)/lab.c ds4.h
	$(CC) $(QUALITY_CFLAGS) -c -o $@ $<
ifeq ($(UNAME_S),Darwin)
ds41_metal.o: ds4_metal.m $(LAB)/trellis.inc $(LAB)/rescale.h
	$(CC) $(filter-out -ffast-math,$(OBJCFLAGS)) -DDS4_QUANT_LAB -c -o $@ $<
ds41-trace: ds4_cli.o ds4_help.o ds4_prompt_prefix.o linenoise.o ds41_lab.o ds41_metal.o $(filter-out ds4.o ds4_metal.o,$(CORE_OBJS)) rax.o ds4_gpu_args.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)
ds41-fit: ds41_run.o ds41_lab.o ds41_metal.o $(filter-out ds4.o ds4_metal.o,$(CORE_OBJS)) rax.o ds4_gpu_args.o
	$(CC) $(CFLAGS) -o $@ $^ $(METAL_LDLIBS)
else
ds41-fit: ds41_run.o ds41_lab.o $(filter-out ds4.o,$(CORE_OBJS)) rax.o ds4_gpu_args.o
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
endif
