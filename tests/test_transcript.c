#include "ds4_prompt_prefix.h"
#include "ds4_transcript.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        failures++; \
    } \
} while (0)

static char *read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long n = ftell(fp);
    if (n < 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    char *buf = malloc((size_t)n + 1);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, fp);
    fclose(fp);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static void test_multi_turn_file(void) {
    ds4_transcript t;
    ds4_transcript_init(&t);
    CHECK(ds4_transcript_set_system(&t, "Be terse; use \"quotes\" & <tags>.") == 0);
    CHECK(ds4_transcript_add(&t, DS4_TRANSCRIPT_USER,
                             "Hello\nline two") == 0);
    CHECK(ds4_transcript_add(&t, DS4_TRANSCRIPT_ASSISTANT,
                             "Hi & welcome") == 0);
    CHECK(ds4_transcript_add(&t, DS4_TRANSCRIPT_USER,
                             "special: \\ / \" \xcf\x80") == 0);
    CHECK(ds4_transcript_add(&t, DS4_TRANSCRIPT_ASSISTANT,
                             "ok\nmulti-line reply") == 0);
    CHECK(ds4_transcript_message_count(&t) == 5);

    char path[] = "/tmp/ds4-transcript-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        ds4_transcript_free(&t);
        return;
    }
    CHECK(close(fd) == 0);

    char error[256] = {0};
    CHECK(ds4_transcript_save(&t, path, error, sizeof(error)) == 0);
    CHECK(error[0] == '\0');

    size_t len = 0;
    char *got = read_file(path, &len);
    CHECK(got != NULL);
    static const char expected[] =
        "SYSTEM: Be terse; use \"quotes\" & <tags>.\n"
        "USER: Hello\n"
        "line two\n"
        "ASSISTANT: Hi & welcome\n"
        "USER: special: \\ / \" \xcf\x80\n"
        "ASSISTANT: ok\n"
        "multi-line reply\n";
    CHECK(got && len == sizeof(expected) - 1 &&
          memcmp(got, expected, len) == 0);
    free(got);
    CHECK(unlink(path) == 0);
    ds4_transcript_free(&t);
}

static void test_empty_conversation(void) {
    ds4_transcript t;
    ds4_transcript_init(&t);
    CHECK(ds4_transcript_message_count(&t) == 0);

    char path[] = "/tmp/ds4-transcript-empty-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        ds4_transcript_free(&t);
        return;
    }
    CHECK(close(fd) == 0);

    char error[256] = {0};
    CHECK(ds4_transcript_save(&t, path, error, sizeof(error)) == 0);
    size_t len = 0;
    char *got = read_file(path, &len);
    CHECK(got != NULL && len == 0);
    free(got);
    CHECK(unlink(path) == 0);

    CHECK(ds4_transcript_set_system(&t, "only system") == 0);
    CHECK(ds4_transcript_message_count(&t) == 1);
    char syspath[] = "/tmp/ds4-transcript-system-XXXXXX";
    fd = mkstemp(syspath);
    CHECK(fd >= 0);
    if (fd >= 0) {
        CHECK(close(fd) == 0);
        CHECK(ds4_transcript_save(&t, syspath, error, sizeof(error)) == 0);
        got = read_file(syspath, &len);
        CHECK(got && !strcmp(got, "SYSTEM: only system\n"));
        free(got);
        CHECK(unlink(syspath) == 0);
    }
    ds4_transcript_free(&t);
}

static void test_save_arg_matches_read(void) {
    char missing[] = "/save";
    CHECK(ds4_transcript_trim(missing + 5)[0] == '\0');

    char spaces[] = "/save   \t  ";
    CHECK(ds4_transcript_trim(spaces + 5)[0] == '\0');

    char padded[] = "/save  out.txt  ";
    CHECK(!strcmp(ds4_transcript_trim(padded + 5), "out.txt"));

    char inner[] = "/save  my file.txt";
    CHECK(!strcmp(ds4_transcript_trim(inner + 5), "my file.txt"));

    /* `/read` keeps matching quotes as part of the path. */
    char quoted[] = "/save \"quoted file.txt\"";
    CHECK(!strcmp(ds4_transcript_trim(quoted + 5), "\"quoted file.txt\""));
}

static void check_prefix_roundtrip(const char *system,
                                   const char *user,
                                   const char *assistant) {
    ds4_transcript t;
    ds4_transcript_init(&t);
    CHECK(ds4_transcript_set_system(&t, system) == 0);
    CHECK(ds4_transcript_add(&t, DS4_TRANSCRIPT_USER, user) == 0);
    CHECK(ds4_transcript_add(&t, DS4_TRANSCRIPT_ASSISTANT, assistant) == 0);

    char path[] = "/tmp/ds4-transcript-prefix-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        ds4_transcript_free(&t);
        return;
    }
    CHECK(close(fd) == 0);

    char error[256] = {0};
    CHECK(ds4_transcript_save(&t, path, error, sizeof(error)) == 0);
    ds4_transcript_free(&t);

    ds4_prompt_prefix prefix = {0};
    CHECK(ds4_prompt_prefix_load(&prefix, path, error, sizeof(error)) == 0);
    CHECK(prefix.count == 2);
    if (prefix.count == 2) {
        CHECK(prefix.turns[0].role == DS4_PROMPT_PREFIX_USER);
        CHECK(!strcmp(prefix.turns[0].content, user));
        CHECK(prefix.turns[1].role == DS4_PROMPT_PREFIX_ASSISTANT);
        CHECK(!strcmp(prefix.turns[1].content, assistant));
    }
    ds4_prompt_prefix_free(&prefix);
    CHECK(unlink(path) == 0);
}

static void test_save_prefix_roundtrip(void) {
    /* Default CLI system prompt, and an explicit --system value. */
    check_prefix_roundtrip("You are a helpful assistant",
                           "hello",
                           "hi there");
    check_prefix_roundtrip("Be terse; use \"quotes\" & <tags>.",
                           "Hello\nline two",
                           "Hi & welcome");
    /* --system '' omits the SYSTEM: header. */
    check_prefix_roundtrip("", "plain user", "plain assistant");
}

static void test_unwritable_path(void) {
    ds4_transcript t;
    ds4_transcript_init(&t);
    CHECK(ds4_transcript_add(&t, DS4_TRANSCRIPT_USER, "hi") == 0);

    char error[256] = {0};
    CHECK(ds4_transcript_save(&t, "/no-such-ds4-dir/out.txt",
                              error, sizeof(error)) != 0);
    CHECK(strstr(error, "/no-such-ds4-dir/out.txt") != NULL);
    CHECK(strstr(error, strerror(ENOENT)) != NULL);

    CHECK(ds4_transcript_save(&t, "", error, sizeof(error)) != 0);
    CHECK(strstr(error, "invalid") != NULL);
    ds4_transcript_free(&t);
}

int main(void) {
    test_multi_turn_file();
    test_empty_conversation();
    test_save_arg_matches_read();
    test_save_prefix_roundtrip();
    test_unwritable_path();
    if (failures) {
        fprintf(stderr, "%d transcript test(s) failed\n", failures);
        return 1;
    }
    puts("transcript tests passed");
    return 0;
}
