/* Keep the layout of ds4_engine_options out of the Python FFI. */
#include "../ds4.h"
#include <stdlib.h>

int ds4_clef_open(const char *path, int context, ds4_engine **engine, ds4_session **session) {
    const ds4_engine_options options = {
        .model_path = path,
        .backend = DS4_BACKEND_METAL,
        .context_size = context,
        .power_percent = 100,
    };
    if (context < 1 || context > 16384 || ds4_engine_open(engine, &options)) return 1;
    if (!ds4_engine_clef_rows(*engine, NULL, 0, NULL, 0) ||
        ds4_session_create(session, *engine, context)) {
        ds4_engine_close(*engine);
        *engine = NULL;
        return 1;
    }
    return 0;
}

/* The encoder and the token template share one owner per request. */
ds4_vision_span *ds4_clef_images(void) {
    return calloc(4, sizeof(ds4_vision_span));
}

void ds4_clef_images_free(ds4_vision_span *images) {
    for (int i = 0; i < 4; i++) ds4_vision_embedding_free(&images[i].embedding);
    free(images);
}

int ds4_clef_image(ds4_engine *engine, ds4_vision_span *images, int i, const uint8_t *data,
                   size_t bytes, int start, char *err, size_t errlen) {
    if (!images || i < 0 || i >= 4 || start < 0 || images[i].embedding.data) return 0;
    if (!ds4_engine_vision_encode_memory(engine, data, bytes, &images[i].embedding, err, errlen))
        return 0;
    images[i].token_start = (uint32_t)start;
    return (int)images[i].embedding.token_count;
}
