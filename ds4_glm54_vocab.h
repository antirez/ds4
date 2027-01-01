#ifndef DS4_GLM54_VOCAB_H
#define DS4_GLM54_VOCAB_H

#include <stdbool.h>
#include <stddef.h>

enum { GLM54_BASE_TOKENS = 154820, GLM54_TEXT_TOKENS = 154856 };
struct ds4_vocab;

/* The caller owns the byte storage borrowed by the ds4 vocabulary. */
char *glm54_read_vocab(const char *root, struct ds4_vocab *vocab);
bool glm54_init_vocab(struct ds4_vocab *v, const char *root, char **storage);
bool glm54_add_piece(struct ds4_vocab *vocab, int id, const char *bytes, size_t len);

#endif
