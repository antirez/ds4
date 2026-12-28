#include <stdio.h>
#include <stdlib.h>
static inline void __attribute__((noreturn,cold)) cut_at(const char *file, int line) { fprintf(stderr, "ds4: internal error at %s:%d\n", file, line); fflush(stderr); exit(70); }
#define CUT(line) cut_at(__FILE_NAME__, line)
