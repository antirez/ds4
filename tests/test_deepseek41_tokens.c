/* V4.1 grounding markers must be matched as special tokens in rendered chat,
 * and only when the vocabulary has them. No model is needed. */
#include "../ds4.c"
#include <assert.h>

int main(void) {
    ds4_vocab v;
    memset(&v, 0xff, sizeof(v)); /* Every special id starts absent (-1). */
    const struct { const char *text; int *id; } markers[] = {
        {"<｜ref｜>", &v.ref_start_id},         {"<｜/ref｜>", &v.ref_end_id},
        {"<｜box｜>", &v.box_start_id},         {"<｜/box｜>", &v.box_end_id},
        {"<｜point｜>", &v.point_start_id},     {"<｜/point｜>", &v.point_end_id},
        {"<｜polygon｜>", &v.polygon_start_id}, {"<｜/polygon｜>", &v.polygon_end_id},
    };
    const size_t n = sizeof(markers) / sizeof(markers[0]);
    for (size_t i = 0; i < n; i++) *markers[i].id = 129271 + (int)i;

    for (size_t i = 0; i < n; i++) {
        int token = -1;
        size_t len = 0;
        assert(special_token_at(&v, markers[i].text, &token, &len));
        assert(token == *markers[i].id && len == strlen(markers[i].text));
    }

    int token = -1;
    size_t len = 0;
    v.box_start_id = -1;
    assert(!special_token_at(&v, "<｜box｜>[0,0,10,10]", &token, &len));
    puts("V4.1 grounding special tokens: PASS");
    return 0;
}
