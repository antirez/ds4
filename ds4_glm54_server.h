#ifndef DS4_GLM54_SERVER_H
#define DS4_GLM54_SERVER_H

#include "ds4_glm54.h"

ds4_engine *glm54_server_open(const ds4_engine_options *opt);
void glm54_server_close(ds4_engine *e);
ds4_session *glm54_server_session(ds4_engine *e, int ctx_size);
bool glm54_server_image(ds4_engine *e, const uint8_t *bytes, size_t size,
                        ds4_vision_embedding *out, char *err, size_t errlen);
int glm54_server_decode(ds4_session *s, int token, bool verify, int accepted[2],
                        int *count, char *err, size_t errlen);

#endif
