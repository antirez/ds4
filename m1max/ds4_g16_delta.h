
#ifndef LLMS_G16_DELTA_READER_H
#define LLMS_G16_DELTA_READER_H
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { G16D_OLD=3502080, G16D_NEW=3870720, G16D_Q=2949120,
       G16D_S32=368640, G16D_S16=737280, G16D_MASK=483840,
       G16D_PREFIX=72, G16D_HEADER=4096, G16D_LAYERS=40, G16D_EXPERTS=384 };
#include "ds4_g16_scatter.h"

static int g16d_active, g16d_base_fd=-1, g16d_fd[G16D_LAYERS];
#endif
