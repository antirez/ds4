#define _POSIX_C_SOURCE 200809L
#include "ds4_ssd_reader.h"
#include <assert.h>
#include <stdio.h>
#include <signal.h>
#include <unistd.h>

#ifdef DS4_HAVE_URING
static int writer;
static volatile sig_atomic_t delivered;

static void wake_reader(int sig) {
    (void)sig;
    delivered = write(writer, "x", 1) == 1;
}
#endif

static bool check_payload(void *ctx, unsigned id, char *src, unsigned bytes, bool direct) {
    unsigned *seen = ctx;
    assert(bytes == 2 && !memcmp(src, "abcd" + id, bytes));
    if (!seen) return false;
    assert(!(*seen & (1u << id)));
    *seen |= 1u << id;
    if (direct) *seen |= 1u << (id + 8);
    return true;
}

static void test_reader(int fd) {
    ds4_ssd_reader r = {0};
    char buf[2][4];
    unsigned seen = 0;
    ds4_ssd_reader_open(&r, "test", "2", true);
    assert(!ds4_ssd_reader_add(&r, buf[0], 3, 1, 2, 4, 4));
    assert(!ds4_ssd_reader_add(&r, buf[0], 4, 1, 2, 4, 3));
    assert(!ds4_ssd_reader_add(&r, buf[0], 4, UINT64_MAX, 2, 4, UINT64_MAX));
    /* Reject the first completion, then immediately reuse both slots. */
    for (int pass = 0; pass < 2; pass++) {
        for (unsigned i = 0; i < 2; i++)
            assert(ds4_ssd_reader_add(&r, buf[i], 4, i, 2, 4, 4));
        assert(!ds4_ssd_reader_add(&r, buf[0], 4, 0, 2, 4, 4));
        assert(ds4_ssd_reader_flush(&r, fd, fd, check_payload, pass ? &seen : NULL) == !!pass);
    }
    assert(seen == 0x303);
    seen = 0;
    memset(buf, 0, sizeof(buf));
    for (unsigned i = 0; i < 2; i++)
        assert(ds4_ssd_reader_add(&r, buf[i], 4, i, 2, 4, 4));
    assert(ds4_ssd_reader_flush(&r, fd, -1, check_payload, &seen));
    assert(seen == 3 && r.retries == 2 && !r.queue.depth);
    ds4_ssd_reader_close(&r, "test");

    /* EOF in the payload must never publish a partially filled buffer. */
    ds4_ssd_reader_open(&r, "test", "1", true);
    seen = 0;
    assert(ds4_ssd_reader_add(&r, buf[0], 4, 3, 2, 2, 6));
    assert(!ds4_ssd_reader_flush(&r, fd, fd, check_payload, &seen));
    assert(!seen && !r.count && !r.queue.depth && r.retries == 1);
    ds4_ssd_reader_close(&r, "test");
}

int main(void) {
    /* The buffered fallback is also used on hosts without io_uring. */
    FILE *f = tmpfile();
    assert(f && fwrite("abcd", 1, 4, f) == 4 && !fflush(f));
    char buf[3][4] = {{0}};
    assert(ds4_ssd_pread_exact(fileno(f), buf[0], 2, 1));
    assert(!memcmp(buf[0], "bc", 2));
    assert(!ds4_ssd_pread_exact(fileno(f), buf[0], 2, 3) && errno == EIO);
    assert(!ds4_ssd_pread_exact(-1, buf[0], 2, 0) && errno == EBADF);

    ds4_uring q = {0};
    assert(!ds4_uring_open(&q, 0) && !ds4_uring_open(&q, DS4_URING_MAX + 1));
    if (!ds4_uring_open(&q, 3)) {
        fclose(f);
        puts("io_uring: SKIP (kernel, policy or headers)");
        return 0;
    }
    ds4_uring_read reads[] = {{buf[0], 0, 4}, {buf[1], 3, 4}, {buf[2], 4, 4}};
    assert(!ds4_uring_submit(&q, fileno(f), reads, 4));
    /* Wrap both rings, including a short read and EOF in every group. */
    for (unsigned i = 0; i < 128; i++) {
        unsigned seen = 0;
        assert(ds4_uring_submit(&q, fileno(f), reads, 3) == 3);
        for (unsigned j = 0; j < 3; j++) {
            int n;
            unsigned id = ds4_uring_wait(&q, &n);
            assert(id < 3 && !(seen & (1u << id)));
            seen |= 1u << id;
            assert(n == (id == 0 ? 4 : id == 1 ? 1 : 0));
        }
        assert(!memcmp(buf[0], "abcd", 4) && buf[1][0] == 'd');
    }
    int result;
    assert(ds4_uring_submit(&q, -1, reads, 1) == 1);
    assert(ds4_uring_wait(&q, &result) == 0 && result == -EBADF);
    test_reader(fileno(f));
    fclose(f);
#ifdef DS4_HAVE_URING
    /* A signal interrupts the wait and makes the outstanding read ready. */
    int fd[2];
    assert(pipe(fd) == 0);
    writer = fd[1];
    struct sigaction sa = {0};
    sa.sa_handler = wake_reader;
    assert(sigaction(SIGALRM, &sa, NULL) == 0);
    reads[0].offset = UINT64_MAX;
    assert(ds4_uring_submit(&q, fd[0], reads, 1) == 1);
    ualarm(20000, 0);
    assert(ds4_uring_wait(&q, &result) == 0);
    assert(delivered && result == 1 && buf[0][0] == 'x');
    close(fd[0]);
    close(fd[1]);
#endif
    ds4_uring_close(&q);
    assert(ds4_uring_open(&q, 1));
    ds4_uring_close(&q);
    ds4_uring_close(&q);
    puts("io_uring: PASS");
    return 0;
}
