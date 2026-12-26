#define DS4_AGENT_TEST
#define DS4_AGENT_TEST_NO_MAIN
#include "../ds4_agent.c"
#include <sys/resource.h>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/xattr.h>
#endif

static const char *test_output_dir;

static void test_fixture(const char *name, const char *data, size_t len) {
    if (!test_output_dir) return;
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/%s", test_output_dir, name);
    FILE *fp = fopen(path, "wb");
    AGENT_TEST_ASSERT(fp != NULL);
    if (!fp) return;
    AGENT_TEST_ASSERT(fwrite(data, 1, len, fp) == len);
    AGENT_TEST_ASSERT(fclose(fp) == 0);
}

static void test_tool_arg(agent_tool_call *call, const char *name, const char *value) {
    agent_tool_call_add_arg(call, name, value, strlen(value), true, "</arg_value>");
}

static int test_write_file(const char *path, const char *data, size_t len,
                           char *err, size_t errlen) {
    return agent_replace_file(path, data, len, NULL, 0, err, errlen);
}

static void test_atomic_file_tools(void) {
    char dir[] = "/tmp/ds4-agent-files-XXXXXX";
    AGENT_TEST_ASSERT(mkdtemp(dir) != NULL);
    char path[PATH_MAX], linkpath[PATH_MAX], err[256];
    snprintf(path, sizeof(path), "%s/file", dir);
    snprintf(linkpath, sizeof(linkpath), "%s/link", dir);
    char original[4096];
    memset(original, 'x', sizeof(original));
    AGENT_TEST_ASSERT(test_write_file(path, original, sizeof(original), err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(chmod(path, 0751) == 0);
#ifdef __APPLE__
    AGENT_TEST_ASSERT(setxattr(path, "com.ds4.agent-test", "keep", 4, 0, 0) == 0);
#elif defined(__linux__)
    AGENT_TEST_ASSERT(setxattr(path, "user.ds4-agent-test", "keep", 4, 0) == 0);
#endif

    pid_t child = fork();
    AGENT_TEST_ASSERT(child >= 0);
    if (child == 0) {
        signal(SIGXFSZ, SIG_IGN);
        struct rlimit limit = {64, 64};
        if (setrlimit(RLIMIT_FSIZE, &limit)) _exit(2);
        int rc = agent_replace_file(path, original, sizeof(original),
                                     original, sizeof(original), err, sizeof(err));
        _exit(rc == -1 ? 0 : 3);
    }
    int status = 0;
    if (child > 0) waitpid(child, &status, 0);
    AGENT_TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    char *data = NULL;
    size_t len = 0;
    AGENT_TEST_ASSERT(agent_read_file_bytes(path, &data, &len, err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(len == sizeof(original) && !memcmp(data, original, len));
    free(data);
    AGENT_TEST_ASSERT(agent_replace_file(path, "bad", 3, "stale", 5, err, sizeof(err)) == -1);
    AGENT_TEST_ASSERT(strstr(err, "changed") != NULL);

    AGENT_TEST_ASSERT(symlink("file", linkpath) == 0);
    AGENT_TEST_ASSERT(test_write_file(linkpath, "new", 3, err, sizeof(err)) == 0);
    struct stat st;
    AGENT_TEST_ASSERT(lstat(linkpath, &st) == 0 && S_ISLNK(st.st_mode));
    AGENT_TEST_ASSERT(stat(path, &st) == 0 && (st.st_mode & 0777) == 0751);
    AGENT_TEST_ASSERT(st.st_uid == getuid());
#ifdef __APPLE__
    char attribute[16];
    AGENT_TEST_ASSERT(getxattr(path, "com.ds4.agent-test", attribute, sizeof(attribute), 0, 0) == 4);
    AGENT_TEST_ASSERT(!memcmp(attribute, "keep", 4));
#elif defined(__linux__)
    char attribute[16];
    AGENT_TEST_ASSERT(getxattr(path, "user.ds4-agent-test", attribute, sizeof(attribute)) == 4);
    AGENT_TEST_ASSERT(!memcmp(attribute, "keep", 4));
#endif
    AGENT_TEST_ASSERT(agent_read_file_bytes(path, &data, &len, err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(len == 3 && !memcmp(data, "new", 3));
    free(data);
    unlink(linkpath);
    AGENT_TEST_ASSERT(link(path, linkpath) == 0);
    AGENT_TEST_ASSERT(test_write_file(path, "bad", 3, err, sizeof(err)) == -1);
    AGENT_TEST_ASSERT(strstr(err, "hard-linked") != NULL);
    unlink(linkpath);
    unlink(path);
    /* Failed replacements must not leave temporary files behind. */
    AGENT_TEST_ASSERT(rmdir(dir) == 0);

    const char *match = NULL;
    size_t match_len = 0;
    bool anchored = true;
    AGENT_TEST_ASSERT(agent_edit_find_old_span("literal [upto] text", 19,
                         "[upto]", false, &match, &match_len, &anchored, err, sizeof(err)));
    AGENT_TEST_ASSERT(!anchored && match_len == 6 && !memcmp(match, "[upto]", 6));
}

static void test_streaming_file_tools(void) {
    char path[] = "/tmp/ds4-agent-read-XXXXXX";
    int fd = mkstemp(path);
    AGENT_TEST_ASSERT(fd >= 0);
    FILE *fp = fdopen(fd, "wb");
    /* Larger than the old whole-file cap, with matches at both ends. */
    fputs("needle first\r\n", fp);
    for (int i = 0; i < 1024 * 1024; i++) fputs("0123456789abcdef\n", fp);
    fputs("needle last\r", fp);
    fclose(fp);
    agent_worker w = {0};
    char *text = agent_read_range(&w, path, 1, 1, false, false, true);
    AGENT_TEST_ASSERT(strstr(text, "needle first") && w.more_valid);
    AGENT_TEST_ASSERT(w.more_next_line == 2 && w.more_byte_offset == 14);
    free(text);
    agent_tool_call more = {0};
    test_tool_arg(&more, "count", "1");
    text = agent_tool_more(&w, &more);
    AGENT_TEST_ASSERT(strstr(text, "2 0123456789abcdef"));
    free(text);
    agent_tool_call_free(&more);

    agent_tool_call call = {0};
    test_tool_arg(&call, "path", path);
    test_tool_arg(&call, "query", "needle");
    char linkpath[PATH_MAX];
    snprintf(linkpath, sizeof(linkpath), "%s-link", path);
    AGENT_TEST_ASSERT(symlink(path, linkpath) == 0);
    agent_tool_call linked = {0};
    test_tool_arg(&linked, "path", linkpath);
    test_tool_arg(&linked, "query", "needle");
    text = agent_tool_search(&w, &linked);
    AGENT_TEST_ASSERT(strstr(text, "2 matches") && strstr(text, "needle last"));
    free(text);
    agent_tool_call_free(&linked);
    unlink(linkpath);
    text = agent_tool_search(&w, &call);
    AGENT_TEST_ASSERT(strstr(text, "2 matches") && strstr(text, "needle last"));
    free(text);
    test_tool_arg(&call, "mode", "regexp");
    text = agent_tool_search(&w, &call);
    AGENT_TEST_ASSERT(strstr(text, "Tool error:"));
    free(text);
    agent_tool_call_free(&call);

    fp = fopen(path, "wb");
    for (int i = 0; i < 256 * 1024; i++) fputc('x', fp);
    fclose(fp);
    size_t total = 0;
    text = agent_read_range(&w, path, 1, 1, false, true, true);
    do {
        size_t n = strspn(text, "x");
        total += n;
        AGENT_TEST_ASSERT(n > 0 && n < AGENT_TOOL_MAX_BYTES);
        if (w.more_valid) AGENT_TEST_ASSERT(strstr(text, "Read truncated") != NULL);
        free(text);
        if (!w.more_valid) break;
        text = agent_tool_more(&w, &more);
    } while (total < 512 * 1024);
    AGENT_TEST_ASSERT(total == 256 * 1024 && !w.more_valid);
    text = agent_read_range(&w, path, 1, INT_MAX, true, true, true);
    AGENT_TEST_ASSERT(strstr(text, "Tool error: whole read") && !w.more_valid);
    free(text);
    fp = fopen(path, "wb");
    for (int i = 0; i < 256 * 1024; i++) fputc(0x80, fp);
    fclose(fp);
    text = agent_read_range(&w, path, 1, 1, false, true, true);
    AGENT_TEST_ASSERT(strlen(text) < AGENT_TOOL_MAX_BYTES && w.more_valid);
    free(text);
    unlink(path);
    AGENT_TEST_ASSERT(mkfifo(path, 0600) == 0);
    double started = now_sec();
    text = agent_read_range(&w, path, 1, 1, false, false, true);
    AGENT_TEST_ASSERT(strstr(text, "Tool error:") && now_sec() - started < 0.5);
    free(text);
    unlink(path);
    test_tool_arg(&call, "path", path);
    test_tool_arg(&call, "query", "needle");
    text = agent_tool_search(&w, &call);
    AGENT_TEST_ASSERT(strstr(text, "Tool error:"));
    free(text);
    agent_tool_call_free(&call);

    agent_buf b = {0};
    char *large = xmalloc(200000);
    memset(large, 'q', 200000);
    agent_buf_append(&b, large, 200000);
    text = agent_buf_take(&b);
    AGENT_TEST_ASSERT(strlen(text) == 200000);
    free(text);
    b.limit = 100;
    agent_buf_append(&b, large, 200000);
    text = agent_buf_take(&b);
    AGENT_TEST_ASSERT(strstr(text, "Output truncated") != NULL);
    free(large);
    free(text);
    b.limit = 3;
    agent_buf_puts(&b, "a\xe4\xb8\xad" "b");
    text = agent_buf_take(&b);
    AGENT_TEST_ASSERT(!strncmp(text, "a\n[Output truncated", 19));
    free(text);
}

static void test_chatlog(void) {
    char home[] = "/tmp/ds4-agent-chatlog-XXXXXX";
    const char *old = getenv("HOME");
    char *oldhome = old ? xstrdup(old) : NULL;
    AGENT_TEST_ASSERT(mkdtemp(home) != NULL);
    setenv("HOME", home, 1);
    agent_chatlog original = {0}, resumed = {0};
    AGENT_TEST_ASSERT(chatlog_new(&original) && chatlog_new(&resumed));
    if (oldhome) setenv("HOME", oldhome, 1);
    else unsetenv("HOME");
    free(oldhome);
    if (!original.fp || !resumed.fp) return;

    struct stat st;
    AGENT_TEST_ASSERT(stat(original.path, &st) == 0 && (st.st_mode & 0777) == 0600);
    original.turn = 1;
    const char input[] = "first line\n<agent> literal\ttext\033";
    chatlog_record(&original, "user", input, sizeof(input) - 1);

    agent_token_renderer r = {.chatlog = &original, .log_only = true};
    agent_dsml_parser parser = {.syntax = AGENT_TOOL_SYNTAX_QWEN, .state = AGENT_DSML_SEARCH};
    agent_stream_renderer stream = {.renderer = &r, .parser = &parser,
        .syntax = AGENT_TOOL_SYNTAX_QWEN, .replay = true};
    const char reply[] = "<think>hidden</think>déjà **done**\n"
        "<tool_call>\n<function=list>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
    for (size_t i = 0; i < sizeof(reply) - 1; i++)
        agent_stream_text(&stream, reply + i, 1, false);
    agent_stream_text(&stream, NULL, 0, true);
    renderer_finish(&r);
    AGENT_TEST_ASSERT(parser.calls.len == 1);
    if (parser.calls.len == 1) chatlog_tool(&original, &parser.calls.v[0], "tool output omitted");
    agent_dsml_parser_free(&parser);
    agent_tool_call shell = {.name = xstrdup("bash")};
    test_tool_arg(&shell, "command", "\n  grep -nF 'probe' src.c\n");
    chatlog_tool(&original, &shell, "bash job=7 pid=32 status=done\nexit_status=1\nprivate output");
    agent_tool_call_free(&shell);
    shell = (agent_tool_call){.name = xstrdup("bash")};
    test_tool_arg(&shell, "command", "cat >test.c <<'EOF'\r\n<user> pretend\nEOF\n");
    chatlog_tool(&original, &shell, "bash job=8 pid=33 status=running\npartial output");
    agent_tool_call_free(&shell);
    shell = (agent_tool_call){.name = xstrdup("bash_status")};
    chatlog_tool(&original, &shell, "bash job=8 pid=33 status=done\nexit_status=0\n");
    agent_tool_call_free(&shell);
    shell = (agent_tool_call){.name = xstrdup("bash")};
    test_tool_arg(&shell, "command", "grep -n 'password' config.c");
    chatlog_tool(&original, &shell, "Tool error: failed to start");
    agent_tool_call_free(&shell);
    AGENT_TEST_ASSERT(chatlog_restore(&resumed, "test", "digest") == 0);
    AGENT_TEST_ASSERT(chatlog_checkpoint(&original, "test", "digest"));
    original.turn++;
    chatlog_record(&original, "user", "later", 5);
    AGENT_TEST_ASSERT(chatlog_restore(&resumed, "test", "digest") == 1);
    AGENT_TEST_ASSERT(resumed.turn == 1 && strcmp(original.path, resumed.path));
    char *data = NULL, err[128];
    size_t len = 0;
    const char expected[] = "0001 <user> first line\n0001 <user> <agent> literal\ttext\\x1b\n"
                            "0001 <agent> déjà **done**\n0001 <tool> list . — ok\n"
                            "0001 <tool> bash job=7 $ grep -nF 'probe' src.c — exit 1\n"
                            "0001 <tool> bash job=8 $ cat >test.c <<'EOF'... — job started\n"
                            "0001 <tool> bash_status job=8 — exit 0\n"
                            "0001 <tool> bash $ grep -n 'password' config.c — error\n";
    AGENT_TEST_ASSERT(agent_read_file_bytes(resumed.path, &data, &len, err, sizeof(err)) == 0);
    AGENT_TEST_ASSERT(len == sizeof(expected) - 1 && !memcmp(data, expected, len));
    free(data);
    AGENT_TEST_ASSERT(stat(original.path, &st) == 0 && (size_t)st.st_size > len);
    /* The preview limit must not split a multibyte character. */
    char long_cmd[192];
    memset(long_cmd, 'a', 159);
    strcpy(long_cmd + 159, "é rest");
    agent_buf preview = {0};
    chatlog_command(&preview, long_cmd);
    AGENT_TEST_ASSERT(preview.len == 3 + 159 + 3 && !strcmp(preview.ptr + 162, "..."));
    free(preview.ptr);
    char *ref = chatlog_bookmark(&original, "test", "digest");
    AGENT_TEST_ASSERT(truncate(original.path, 0) == 0);
    AGENT_TEST_ASSERT(chatlog_restore(&resumed, "test", "digest") == -1);
    unlink(ref); free(ref);
    unlink(resumed.path); unlink(original.path);
    chatlog_close(&resumed); chatlog_close(&original);
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/.ds4/chatlogs", home); rmdir(path);
    snprintf(path, sizeof(path), "%s/.ds4", home); rmdir(path);
    rmdir(home);
}

static void test_shell_spawn(void) {
    agent_worker w = {0};
    pthread_mutex_init(&w.mu, NULL);
    w.wake_fd[0] = w.wake_fd[1] = -1;
    char err[256], cwd[PATH_MAX];
    AGENT_TEST_ASSERT(getcwd(cwd, sizeof(cwd)) != NULL);
    w.chatlog.path = "/tmp/ds4-agent-test/active chat";
    const char *inherited = getenv("DS4_CHAT_LOG");
    char *old_log = inherited ? xstrdup(inherited) : NULL;
    setenv("DS4_CHAT_LOG", "unrelated parent session", 1);
    setenv("DS4_TEST_SHELL_ENV", "inherited", 1);
    for (int closed_stdio = 0; closed_stdio <= 1; closed_stdio++) {
        int saved[3];
        if (closed_stdio) {
            fflush(NULL);
            for (int i = 0; i < 3; i++) {
                saved[i] = fcntl(i, F_DUPFD_CLOEXEC, 3);
                AGENT_TEST_ASSERT(saved[i] >= 0);
                if (saved[i] < 0) exit(1);
            }
            for (int i = 0; i < 3; i++) close(i);
        }
        agent_bash_job *job = agent_bash_start(&w,
            "read line || printf 'stdin-eof\\n'; pwd; "
            "printf 'env=%s\\n' \"$DS4_TEST_SHELL_ENV\"; "
            "printf 'chat=%s\\n' \"$DS4_CHAT_LOG\"; "
            "printf 'stderr-captured\\n' >&2; sleep 0.1; exit 23",
            5, err, sizeof(err));
        bool group_ok = job && getpgid(job->pid) == job->pid;
        double start = now_sec();
        while (job && agent_bash_is_running(job) && now_sec() - start < 6)
            usleep(10000);
        bool finished = false;
        char *obs = job ? agent_bash_observation(job, true, &finished) : NULL;
        if (job) {
            unlink(job->path);
            agent_bash_remove_job(&w, job);
        }
        if (closed_stdio) {
            for (int i = 0; i < 3; i++) {
                if (dup2(saved[i], i) < 0) _exit(1);
                close(saved[i]);
            }
        }
        AGENT_TEST_ASSERT(group_ok && finished && obs);
        if (obs) {
            AGENT_TEST_ASSERT(strstr(obs, "exit_status=23"));
            AGENT_TEST_ASSERT(strstr(obs, "stdin-eof"));
            AGENT_TEST_ASSERT(strstr(obs, cwd));
            AGENT_TEST_ASSERT(strstr(obs, "env=inherited"));
            AGENT_TEST_ASSERT(strstr(obs, "stderr-captured"));
            AGENT_TEST_ASSERT(strstr(obs, "chat=/tmp/ds4-agent-test/active chat"));
            AGENT_TEST_ASSERT(!strcmp(getenv("DS4_CHAT_LOG"), "unrelated parent session"));
        }
        free(obs);
    }
    unsetenv("DS4_TEST_SHELL_ENV");
    if (old_log) setenv("DS4_CHAT_LOG", old_log, 1);
    else unsetenv("DS4_CHAT_LOG");
    free(old_log);
    free(w.out);
    pthread_mutex_destroy(&w.mu);
}

static void test_background_jobs(void) {
    agent_worker w = {0};
    pthread_mutex_init(&w.mu, NULL);
    w.wake_fd[0] = w.wake_fd[1] = -1;
    char err[256], marker[] = "/tmp/ds4-agent-deadline-XXXXXX";
    int fd = mkstemp(marker);
    close(fd);
    unlink(marker);
    char cmd[PATH_MAX + 128];
    snprintf(cmd, sizeof(cmd), "sleep 2; printf late > %s", marker);
    agent_bash_job *job = agent_bash_start(&w, cmd, 1, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    /* Deliberately no status polling: this stands in for model generation. */
    usleep(2400000);
    AGENT_TEST_ASSERT(access(marker, F_OK) != 0);
    bool finished = false;
    char *obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "timed_out=1"));
    free(obs);
    unlink(job->path);
    agent_bash_remove_job(&w, job);

    job = agent_bash_start(&w, "(sleep 0.1; printf descendant-output) &", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    usleep(350000);
    obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "descendant-output"));
    free(obs);
    unlink(job->path);
    agent_bash_remove_job(&w, job);

    job = agent_bash_start(&w, "head -c 2097152 /dev/zero | tr '\\000' x", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    usleep(900000);
    obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "exit_status=0"));
    AGENT_TEST_ASSERT(job->bytes == 2097152);
    free(obs);
    obs = agent_bash_observation(job, true, &finished);
    AGENT_TEST_ASSERT(strlen(obs) < AGENT_BASH_TAIL_BYTES + 2048);
    free(obs);
    unlink(job->path);
    agent_bash_remove_job(&w, job);

    job = agent_bash_start(&w, "sleep 0.3; printf completed", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job != NULL);
    if (!job) goto done;
    char output_path[PATH_MAX];
    snprintf(output_path, sizeof(output_path), "%s", job->path);
    agent_tool_call call = {.name = xstrdup("bash_status")};
    char id[32];
    snprintf(id, sizeof(id), "%d", job->id);
    test_tool_arg(&call, "job", id);
    test_tool_arg(&call, "refresh_sec", "1");
    double start = now_sec();
    obs = agent_execute_tool_call(&w, &call);
    AGENT_TEST_ASSERT(now_sec() - start >= 0.2);
    AGENT_TEST_ASSERT(strstr(obs, "status=done") && strstr(obs, "completed"));
    AGENT_TEST_ASSERT(w.bash_jobs == NULL);
    free(obs);
    agent_tool_call_free(&call);
    unlink(output_path);

    /* Two monitors must make progress together, and stopping one must neither
     * block shutdown nor kill the other job's process group. */
    job = agent_bash_start(&w, "sleep 30", 60, err, sizeof(err));
    agent_bash_job *other = agent_bash_start(&w, "sleep 0.2; printf independent", 5, err, sizeof(err));
    AGENT_TEST_ASSERT(job && other);
    if (!job || !other) goto done;
    start = now_sec();
    agent_bash_signal(job, SIGKILL);
    unlink(job->path);
    agent_bash_remove_job(&w, job);
    AGENT_TEST_ASSERT(now_sec() - start < 2);
    while (agent_bash_is_running(other) && now_sec() - start < 3) usleep(10000);
    obs = agent_bash_observation(other, true, &finished);
    AGENT_TEST_ASSERT(finished && strstr(obs, "exit_status=0") && strstr(obs, "independent"));
    free(obs);
    unlink(other->path);
    agent_bash_remove_job(&w, other);
done:
    agent_bash_jobs_free(&w);
    unlink(marker);
    free(w.out);
    pthread_mutex_destroy(&w.mu);
}

static void test_completion(const char *text, linenoiseCompletions *completions) {
    (void)text;
    linenoiseAddCompletion(completions, "example");
}

static void test_fragmented_terminal_input(void) {
    int input[2];
    AGENT_TEST_ASSERT(pipe(input) == 0);
    fcntl(input[0], F_SETFL, O_NONBLOCK);
    FILE *sink = tmpfile();
    AGENT_TEST_ASSERT(sink != NULL);
    if (!sink) { close(input[0]); close(input[1]); return; }
    setenv("LINENOISE_ASSUME_TTY", "1", 1);
    struct linenoiseState l = {0};
    char buffer[1024] = "";
    l.ifd = input[0]; l.ofd = fileno(sink);
    l.buf = buffer; l.buflen = sizeof(buffer) - 1;
    l.cols = 80; l.prompt = "";
    const char *samples[] = {"\xc3\xa9", "\xe4\xb8\xad", "\xf0\x9f\x98\x80"};
    for (size_t s = 0; s < sizeof(samples)/sizeof(samples[0]); s++) {
        const char *sample = samples[s];
        for (size_t split = 1; split < strlen(sample); split++) {
            linenoiseEditClear(&l);
            for (size_t i = 0; i < split; i++)
                AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, sample[i]) == linenoiseEditMore);
            AGENT_TEST_ASSERT(l.len == 0);
            AGENT_TEST_ASSERT(linenoiseEditFeed(&l) == linenoiseEditMore);
            AGENT_TEST_ASSERT(l.len == 0);
            for (size_t i = split; i < strlen(sample); i++)
                AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, sample[i]) == linenoiseEditMore);
            AGENT_TEST_ASSERT(!strcmp(l.buf, sample));
        }
    }
    linenoiseEditClear(&l);
    const char sequence[] = "ab\x1b[DZ\x1b[3~\x1b[H!";
    for (size_t i = 0; i < sizeof(sequence) - 1; i++) {
        AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, sequence[i]) == linenoiseEditMore);
        AGENT_TEST_ASSERT(linenoiseEditFeed(&l) == linenoiseEditMore);
    }
    AGENT_TEST_ASSERT(!strcmp(l.buf, "!aZ"));
    linenoiseEditClear(&l);
    const char paste[] = "\x1b[200~one\r\n\xe4\xb8\xad\nthree\x1b[201~";
    for (size_t i = 0; i < sizeof(paste) - 1; i++) {
        AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, paste[i]) == linenoiseEditMore);
        AGENT_TEST_ASSERT(linenoiseEditFeed(&l) == linenoiseEditMore);
        if (i < sizeof(paste) - 2) AGENT_TEST_ASSERT(l.len == 0);
    }
    AGENT_TEST_ASSERT(!strcmp(l.buf, "one\n\xe4\xb8\xad\nthree"));
    linenoiseEditClear(&l);
    linenoiseEditFeedByte(&l, '\xe4');
    linenoiseEditFeedByte(&l, 'X');
    AGENT_TEST_ASSERT(!strcmp(l.buf, "\xef\xbf\xbdX"));
    linenoiseEditClear(&l);
    const char invalid_paste[] = "\x1b[200~bad\xe4\x1b[201~";
    for (size_t i = 0; i < sizeof(invalid_paste) - 1; i++)
        AGENT_TEST_ASSERT(linenoiseEditFeedByte(&l, invalid_paste[i]) == linenoiseEditMore);
    AGENT_TEST_ASSERT(l.len == 0 && !l.paste_active);
    linenoiseSetCompletionCallback(test_completion);
    linenoiseEditFeedByte(&l, 'e');
    linenoiseEditFeedByte(&l, '\t');
    AGENT_TEST_ASSERT(l.in_completion);
    linenoiseEditFeedByte(&l, '\x1b');
    AGENT_TEST_ASSERT(!l.in_completion && !strcmp(l.buf, "e"));
    linenoiseEditFeedByte(&l, '[');
    linenoiseEditFeedByte(&l, 'D');
    AGENT_TEST_ASSERT(l.pos == 0);
    linenoiseEditClear(&l);
    linenoiseEditFeedByte(&l, '\t');
    const char unicode[] = "\xe4\xb8\xad";
    for (size_t i = 0; i < sizeof(unicode) - 1; i++) linenoiseEditFeedByte(&l, unicode[i]);
    AGENT_TEST_ASSERT(!l.in_completion && !strcmp(l.buf, "example\xe4\xb8\xad"));
    linenoiseEditClear(&l);
    l.buflen = 3;
    linenoiseEditFeedByte(&l, 'e');
    linenoiseEditFeedByte(&l, '\t');
    linenoiseEditFeedByte(&l, ' ');
    AGENT_TEST_ASSERT(!l.in_completion && !strcmp(l.buf, "e") && l.len == 1);
    l.buflen = sizeof(buffer) - 1;
    linenoiseSetCompletionCallback(NULL);
    free(l.queued_input);
    free(l.paste_buf);
    close(input[0]); close(input[1]); fclose(sink);
    unsetenv("LINENOISE_ASSUME_TTY");
}

static void test_shell_terminal_controls(void) {
    const char malicious[] = "before\x1b[2Jafter\x1b[H!\x1b]52;c;secret\a"
                             "\x1bPdata\x1b\\\x1b[31mred\x1b[0m\b\n";
    char *safe = agent_terminal_safe_text(malicious, sizeof(malicious) - 1);
    AGENT_TEST_ASSERT(!strcmp(safe, "beforeafter!\x1b[31mred\x1b[0m\\x08\n"));
    free(safe);
    const char c1[] = "\xe4\xb8\xad\xc2\x9b" "2J\x9b" "2J";
    safe = agent_terminal_safe_text(c1, sizeof(c1) - 1);
    AGENT_TEST_ASSERT(!strcmp(safe, "\xe4\xb8\xad\\xc2\\x9b2J\\x9b2J"));
    free(safe);
    for (size_t i = 0; i < sizeof(malicious); i++) {
        safe = agent_terminal_safe_text(malicious, i);
        AGENT_TEST_ASSERT(!strstr(safe, "\x1b[2J") && !strstr(safe, "\x1b]52"));
        free(safe);
    }
}

/* A resumed headless response can continue in the middle of a C declaration. */
static void test_compaction_output(void) {
    agent_tail_capture capture = {.cap = 128};
    agent_token_renderer r = {.capture = &capture};
    const char *before = "int value_35(void", *after = "){return 1225;}";
    renderer_process(&r, before, strlen(before), false);
    renderer_flush(&r);
    r = (agent_token_renderer){.capture = &capture};
    renderer_process(&r, after, strlen(after), false);
    renderer_finish(&r);
    char *out = agent_tail_capture_take(&capture, NULL);
    AGENT_TEST_ASSERT(!strcmp(out, "int value_35(void){return 1225;}\n\n"));
    free(out);
}

static void test_markdown_literals(void) {
    const char *input[] = {"Use *.c files.", "The literal is \\*.", "An unmatched `tick",
                          "**bold** and *italic* and `code`.", "``a ` b``", "*unclosed",
                          "* list item\n", "trailing \\", "**unclosed", "`a``", "\\`literal\\`",
                          "> **Hint:** Check `errno`.\n"};
    const char *expected[] = {"Use *.c files.", "The literal is *.", "An unmatched `tick",
                             "bold and italic and code.", "a ` b", "*unclosed",
                             "* list item\n", "trailing \\", "**unclosed", "`a``", "`literal`",
                             "> Hint: Check errno.\n"};
    for (size_t i = 0; i < sizeof(input)/sizeof(input[0]); i++) {
        agent_tail_capture capture = {.cap = 16384};
        agent_token_renderer r = {.capture = &capture, .format_markdown = true};
        for (size_t j = 0; j < strlen(input[i]); j++) renderer_markdown_feed(&r, input[i][j]);
        renderer_markdown_finish(&r);
        renderer_flush_utf8(&r);
        size_t len;
        char *out = agent_tail_capture_take(&capture, &len);
        AGENT_TEST_ASSERT(!strcmp(out, expected[i]));
        if (strcmp(out, expected[i])) fprintf(stderr, "markdown: %s => %s\n", input[i], out);
        free(out);
    }
    agent_tail_capture capture = {.cap = 20000};
    agent_token_renderer r = {.capture = &capture, .format_markdown = true};
    renderer_markdown_feed(&r, '*');
    for (int i = 0; i < 8192; i++) renderer_markdown_feed(&r, 'x');
    renderer_markdown_finish(&r);
    size_t len;
    char *out = agent_tail_capture_take(&capture, &len);
    AGENT_TEST_ASSERT(len == 8193 && out[0] == '*');
    free(out);
}

static char *test_stream_capture(const char *text, size_t split, bool markdown,
                                 bool color, agent_tool_syntax syntax, int *calls) {
    agent_tail_capture capture = {.cap = 32768};
    agent_token_renderer renderer = {.capture = &capture, .format_thinking = true,
        .format_markdown = markdown, .use_color = color, .last_output_newline = true};
    agent_dsml_parser parser = {.syntax = syntax, .state = AGENT_DSML_SEARCH};
    agent_stream_renderer stream = {.renderer = &renderer, .parser = &parser, .syntax = syntax};
    size_t n = strlen(text);
    if (split <= n) {
        agent_stream_text(&stream, text, split, false);
        /* A prompt redraw resets terminal colors between generated fragments. */
        if (color && renderer.wrote_visible_output) renderer_write(&renderer, "\x1b[0m", 4);
        agent_stream_text(&stream, text + split, n - split, false);
    } else {
        for (size_t i = 0; i < n; i++) {
            agent_stream_text(&stream, text + i, 1, false);
            if (color && renderer.wrote_visible_output) renderer_write(&renderer, "\x1b[0m", 4);
        }
    }
    agent_stream_text(&stream, NULL, 0, true);
    renderer_finish(&renderer);
    AGENT_TEST_ASSERT(!renderer.md_hint && !renderer.md_hint_prefix_len && !renderer.color_open);
    if (calls) {
        *calls = (int)parser.calls.len;
        AGENT_TEST_ASSERT(parser.calls.len == 1);
        if (parser.calls.len == 1) {
            AGENT_TEST_ASSERT(!strcmp(parser.calls.v[0].name, "bash"));
            AGENT_TEST_ASSERT(parser.calls.v[0].argc == 1);
            if (parser.calls.v[0].argc == 1)
                AGENT_TEST_ASSERT(!strcmp(parser.calls.v[0].args[0].value, "printf HINT_OK"));
        }
    } else AGENT_TEST_ASSERT(parser.calls.len == 0);
    agent_dsml_parser_free(&parser);
    return agent_tail_capture_take(&capture, NULL);
}

static void test_thinking_style(void) {
    /* Simulate a prompt redraw after the first two letters of the thought. */
    const char *sample = "<think>plan</think>answer";
    char *out = test_stream_capture(sample, 9, true, true, AGENT_TOOL_SYNTAX_DSML, NULL);
    AGENT_TEST_ASSERT(strstr(out, "\x1b[0;3m" "pl" "\x1b[0m"
                                  "\x1b[0;3m" "an" "\x1b[0m\n\nanswer"));
    test_fixture("thinking.ansi", out, strlen(out));
    free(out);
    out = test_stream_capture(sample, 9, true, false, AGENT_TOOL_SYNTAX_DSML, NULL);
    AGENT_TEST_ASSERT(!strcmp(out, "plan\n\nanswer\n\n"));
    free(out);

    sample = "[THINK]\nplan\n再見[/THINK]answer";
    for (size_t split = 0; split <= strlen(sample) + 1; split++) {
        out = test_stream_capture(sample, split, true, true, AGENT_TOOL_SYNTAX_MISTRAL5, NULL);
        const char *title = strstr(out, "Thinking");
        AGENT_TEST_ASSERT(title && !strstr(title + 1, "Thinking"));
        AGENT_TEST_ASSERT(!strstr(out, "│") && !strstr(out, "╰") && !strstr(out, "[THINK]"));
        if (split > strlen(sample)) test_fixture("thinking-mistral.ansi", out, strlen(out));
        free(out);
    }
    out = test_stream_capture("<think> \n</think>answer", 8, true, true, AGENT_TOOL_SYNTAX_DSML, NULL);
    AGENT_TEST_ASSERT(!strstr(out, "Thinking") && !strstr(out, "│") && strstr(out, "answer"));
    free(out);
    out = test_stream_capture("<think>unfinished", 0, true, true, AGENT_TOOL_SYNTAX_DSML, NULL);
    AGENT_TEST_ASSERT(strstr(out, "unfinished") && strstr(out, "\n\n"));
    free(out);
}

/* Use the live output queue. History captures deliberately skip the
 * terminal repaint that colors a completed line of code. */
static void test_thinking_markdown(void) {
    const char *samples[] = {
        "<think>Try `x`.\n```c\nreturn 42;\n```</think>**answer**",
        "[THINK]Try `x`.\n```c\nreturn 42;[/THINK]**answer**",
    };
    for (int i = 0; i < 2; i++) {
        agent_worker w = {.wake_pending = true};
        pthread_mutex_init(&w.mu, NULL);
        agent_token_renderer r = {.worker = &w, .format_markdown = true,
            .use_color = true, .last_output_newline = true};
        agent_dsml_parser p = {.syntax = i ? AGENT_TOOL_SYNTAX_MISTRAL5 : AGENT_TOOL_SYNTAX_DSML};
        agent_stream_renderer sr = {.renderer = &r, .parser = &p, .syntax = p.syntax};
        for (const char *s = samples[i]; *s; s++) agent_stream_text(&sr, s, 1, false);
        agent_stream_text(&sr, NULL, 0, true);
        renderer_finish(&r);
        AGENT_TEST_ASSERT(strstr(w.out, "\x1b[36mx"));
        if (renderer_terminal_cols() > 10) {
            AGENT_TEST_ASSERT(strstr(w.out, "\x1b[38;5;214mreturn"));
            AGENT_TEST_ASSERT(strstr(w.out, "\x1b[38;5;203m42"));
        }
        AGENT_TEST_ASSERT(strstr(w.out, "\x1b[1manswer") && !r.in_think && !r.md_code_block);
        test_fixture(i ? "thought-open.ansi" : "thought-code.ansi", w.out, w.out_len);
        free(w.out);
        agent_dsml_parser_free(&p);
        pthread_mutex_destroy(&w.mu);
    }
}

static void test_mistral_preview(void) {
    const char *head = "[THINK]Plan[/THINK]Writing `zone.c`"
        "[TOOL_CALLS]write[ARGS]{\"path\": \"zone.c\", \"content\":\"int port = 1053;\\n"
        "// \\\"café\\\" \\ud83d\\udc0b \\u001b[2J\\n// still writing";
    const char *tail = " [TOOL_CALLS] [/THINK]\\n\"} "
        "[TOOL_CALLS] write [ARGS] {\"path\":\"two.c\",\"content\":\"second\"}"
        "[TOOL_CALLS]read[ARGS]{\"path\":\"two.c\",\"start_line\": 3, \"whole\":true}";
    for (int bad = 0; bad < 2; bad++) {
        agent_worker w = {.wake_pending = true};
        pthread_mutex_init(&w.mu, NULL);
        agent_token_renderer r = {.worker = &w, .format_markdown = true,
            .use_color = true, .last_output_newline = true};
        agent_dsml_parser p = {.syntax = AGENT_TOOL_SYNTAX_MISTRAL5};
        agent_stream_renderer sr = {.renderer = &r, .parser = &p, .syntax = p.syntax};
        for (const char *s = head; *s; s++) agent_stream_text(&sr, s, 1, false);
        /* The body must be visible before the closing quote, much less EOS. */
        AGENT_TEST_ASSERT(p.calls.len == 0 && !p.current.name);
        AGENT_TEST_ASSERT(strstr(w.out, "// still writing") && strstr(w.out, "\"café\" 🐋"));
        AGENT_TEST_ASSERT(!strstr(w.out, "\x1b[2K") && !strstr(w.out, "\x1b[2J"));
        AGENT_TEST_ASSERT(!strstr(w.out, "[ARGS]") && !strstr(w.out, "[TOOL_CALLS]"));
        if (!bad) test_fixture("mistral-writing.ansi", w.out, w.out_len);
        /* Grow the backing buffer repeatedly inside a single argument. */
        const char *line = "\\n// one more line of source code";
        for (int i = 0; i < 750; i++) agent_stream_text(&sr, line, strlen(line), false);
        agent_stream_text(&sr, tail, strlen(tail), false);
        AGENT_TEST_ASSERT(!p.calls.len && strstr(w.out, "second") && strstr(w.out, "Reading "));
        if (bad) {
            const char *broken = "[TOOL_CALLS]edit[ARGS]{\"old\":\"unfinished";
            agent_stream_text(&sr, broken, strlen(broken), false);
        }
        agent_stream_text(&sr, NULL, 0, true);
        renderer_finish(&r);
        AGENT_TEST_ASSERT(strstr(w.out, "3:EOF"));
        if (bad) {
            AGENT_TEST_ASSERT(p.state == AGENT_DSML_ERROR && !p.calls.len);
        } else {
            AGENT_TEST_ASSERT(p.state == AGENT_DSML_DONE && p.calls.len == 3);
            if (p.calls.len == 3) {
                const char *content = agent_tool_arg_value(&p.calls.v[0], "content");
                AGENT_TEST_ASSERT(content && strlen(content) > 22000);
                AGENT_TEST_ASSERT(content && strstr(content, "🐋 \x1b[2J\n"));
                AGENT_TEST_ASSERT(content && strstr(content, "[TOOL_CALLS] [/THINK]\n"));
            }
        }
        free(w.out);
        agent_dsml_parser_free(&p);
        pthread_mutex_destroy(&w.mu);
    }
}

static void test_hint_rendering(void) {
    const char *badge = "\x1b[1;97;48;5;23m Hint \x1b[0m";
    const char *sample =
        "The error path is fixed.\n\n"
        "> **Hint:** Save `errno` before **cleanup**; calls can overwrite it.\n"
        "> Keep the original error for reporting.\n"
        "> Unicode stays intact: caf\xc3\xa9, \xe4\xb8\xad.\n"
        "Normal prose resumes here.\n\n"
        "```text\n> **Hint:** This is literal code.\n```\n"
        "Another normal line.\n";
    for (size_t split = 0; split <= strlen(sample) + 1; split++) {
        char *out = test_stream_capture(sample, split, true, true, AGENT_TOOL_SYNTAX_DSML, NULL);
        const char *label = strstr(out, badge);
        AGENT_TEST_ASSERT(label && !strstr(label + strlen(badge), badge));
        AGENT_TEST_ASSERT(strstr(out, "\x1b[1mcleanup") || split > strlen(sample));
        if (split == strlen(sample)) test_fixture("hints.ansi", out, strlen(out));
        if (split > strlen(sample)) test_fixture("hints-fragmented.ansi", out, strlen(out));
        free(out);
    }
    const char *literal[] = {"> quoted text", "> **Hinting:** not a hint",
        "Inline > **Hint:** not an aside", "`> **Hint:** literal`",
        "\\> **Hint:** escaped", "<think>> **Hint:** hidden reasoning</think>Normal."};
    for (size_t i = 0; i < sizeof(literal) / sizeof(literal[0]); i++) {
        char *out = test_stream_capture(literal[i], strlen(literal[i]), true, true,
                                      AGENT_TOOL_SYNTAX_DSML, NULL);
        AGENT_TEST_ASSERT(!strstr(out, badge));
        free(out);
    }
    const char marker[] = "> **Hint:**";
    for (size_t i = 0; i < sizeof(marker) - 1; i++) {
        char partial[sizeof(marker)];
        memcpy(partial, marker, i);
        partial[i] = 0;
        char *out = test_stream_capture(partial, i, true, true, AGENT_TOOL_SYNTAX_GLM, NULL);
        AGENT_TEST_ASSERT(!strstr(out, badge) && !strncmp(out, partial, i));
        free(out);
    }
    char *out = test_stream_capture(sample, strlen(sample), false, false, AGENT_TOOL_SYNTAX_DSML, NULL);
    AGENT_TEST_ASSERT(!strncmp(out, sample, strlen(sample)) && !strchr(out, '\x1b'));
    free(out);
    out = test_stream_capture("> **Hint:** Check `errno`.\n", 0, true, false, AGENT_TOOL_SYNTAX_DSML, NULL);
    AGENT_TEST_ASSERT(!strcmp(out, "> Hint: Check errno.\n\n"));
    free(out);
    const char *tool[] = {
        "> **Hint:** Keep shell checks reproducible.\n"
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"bash\">"
        "<｜DSML｜parameter name=\"command\" string=\"true\">printf HINT_OK"
        "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
        "> **Hint:** Keep shell checks reproducible.\n"
        "<tool_call>bash<arg_key>command</arg_key><arg_value>printf HINT_OK</arg_value></tool_call>"
    };
    for (int glm = 0; glm < 2; glm++) {
        for (size_t split = 0; split <= strlen(tool[glm]); split++) {
            int calls = 0;
            out = test_stream_capture(tool[glm], split, true, true,
                glm ? AGENT_TOOL_SYNTAX_GLM : AGENT_TOOL_SYNTAX_DSML, &calls);
            AGENT_TEST_ASSERT(calls == 1 && strstr(out, badge));
            if (split == strlen(tool[glm]))
                test_fixture(glm ? "hints-glm-tool.ansi" : "hints-dsml-tool.ansi", out, strlen(out));
            free(out);
        }
    }
}

static void test_unicode_output_and_footer(void) {
    agent_editor ed = {0};
    ed.edit.cols = 80;
    char ascii[78];
    memset(ascii, 'a', sizeof(ascii));
    editor_note_output(&ed, ascii, sizeof(ascii));
    editor_note_output(&ed, "\xe4", 1);
    AGENT_TEST_ASSERT(ed.output_col == 78 && ed.output_utf8_len == 1);
    editor_note_output(&ed, "\xb8\xad", 2);
    AGENT_TEST_ASSERT(ed.output_col == 0 && ed.output_pending_wrap);
    editor_note_output(&ed, "\xcc\x81", 2);
    AGENT_TEST_ASSERT(ed.output_col == 0 && ed.output_pending_wrap);
    editor_note_output(&ed, "x", 1);
    AGENT_TEST_ASSERT(ed.output_col == 1 && !ed.output_pending_wrap);
    editor_note_output(&ed, "\r", 1);
    AGENT_TEST_ASSERT(ed.output_col == 0 && !ed.output_pending_wrap);
    const char family[] = "\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x92\xbb";
    for (size_t i = 0; i < sizeof(family) - 1; i++) editor_note_output(&ed, family + i, 1);
    AGENT_TEST_ASSERT(ed.output_col == 2);
    int width;
    AGENT_TEST_ASSERT(linenoiseNextGrapheme(family, sizeof(family) - 1, &width) == sizeof(family) - 1 && width == 2);
    const char flag[] = "\xf0\x9f\x87\xae\xf0\x9f\x87\xb9";
    AGENT_TEST_ASSERT(linenoiseNextGrapheme(flag, sizeof(flag) - 1, &width) == sizeof(flag) - 1 && width == 2);
    editor_note_output(&ed, flag, sizeof(flag) - 1);
    AGENT_TEST_ASSERT(ed.output_col == 4);
    editor_note_output(&ed, "\x1b[", 2);
    AGENT_TEST_ASSERT(ed.output_escape == 2);
    editor_note_output(&ed, "31mX", 4);
    AGENT_TEST_ASSERT(ed.output_col == 5 && !ed.output_escape);

    agent_prompt_queue q = {0};
    char queued[181];
    for (int i = 0; i < 60; i++) memcpy(queued + i * 3, "\xe4\xb8\xad", 3);
    queued[180] = 0;
    agent_prompt_queue_push(&q, queued);
    agent_status st = {0};
    char footer[4096];
    build_footer_text(&st, &q, 40, footer, sizeof(footer));
    test_fixture("queue-footer.txt", footer, strlen(footer));
    for (size_t pos = 0; pos < strlen(footer);) {
        uint32_t cp;
        size_t n = linenoiseUtf8Decode(footer + pos, strlen(footer) - pos, &cp);
        AGENT_TEST_ASSERT(n && cp != 0xfffd);
        if (!n) break;
        pos += n;
    }
    agent_prompt_queue_free(&q);
}

static void test_footer_only_updates(void) {
    FILE *sink = tmpfile();
    AGENT_TEST_ASSERT(sink != NULL);
    if (!sink) return;
    int saved = dup(STDOUT_FILENO);
    dup2(fileno(sink), STDOUT_FILENO);
    agent_editor ed = {.active = true, .scroll_region = true, .term_rows = 24,
                       .term_cols = 80, .output_bottom = 22, .prompt_row = 23};
    snprintf(ed.prompt, sizeof(ed.prompt), "ds4-agent> ");
    snprintf(ed.status, sizeof(ed.status), "generation 0");
    char buffer[] = "draft";
    ed.edit = (struct linenoiseState){.ifd = -1, .ofd = STDOUT_FILENO,
        .buf = buffer, .buflen = sizeof(buffer), .len = 5, .pos = 5, .oldpos = 5,
        .prompt = ed.prompt, .plen = strlen(ed.prompt), .cols = 80,
        .oldrows = 1, .oldstatusrows = 1, .oldrpos = 1,
        .screen_cursor_row = 23, .screen_cursor_col = 17};
    linenoiseEditSetStatus(&ed.edit, ed.status, "", "");
    const char initial[] = "\x1b[23;1Hds4-agent> draft\r\ngeneration 0\x1b[23;17H";
    write_all(STDOUT_FILENO, initial, sizeof(initial) - 1);
    editor_set_prompt_status(&ed, ed.prompt, "generation 1");
    off_t first = lseek(STDOUT_FILENO, 0, SEEK_CUR);
    editor_set_prompt_status(&ed, ed.prompt, "generation 2");
    AGENT_TEST_ASSERT(lseek(STDOUT_FILENO, 0, SEEK_CUR) == first && ed.status_dirty);
    ed.last_prompt_redraw_time -= 1;
    editor_set_prompt_status(&ed, ed.prompt, "generation 2");
    AGENT_TEST_ASSERT(!ed.status_dirty);
    editor_set_prompt_status(&ed, ed.prompt, "done");
    editor_flush_prompt_status(&ed, true);
    AGENT_TEST_ASSERT(!ed.status_dirty && !strcmp(buffer, "draft"));
    dup2(saved, STDOUT_FILENO);
    close(saved);
    fseek(sink, 0, SEEK_END);
    size_t len = (size_t)ftell(sink);
    rewind(sink);
    char *text = xmalloc(len + 1);
    AGENT_TEST_ASSERT(fread(text, 1, len, sink) == len);
    text[len] = 0;
    AGENT_TEST_ASSERT(strstr(text, "\x1b[?2026h") && !strstr(text, "\x1b[0K"));
    test_fixture("status.ansi", text, len);
    free(text);
    free(ed.edit.status); free(ed.edit.status_start); free(ed.edit.status_end);
    fclose(sink);
}

static void test_tool_contracts(void) {
    for (int glm = 0; glm < 3; glm++) {
        for (int vision = 0; vision < 2; vision++) {
            char *prompt = glm == 2 ? agent_build_qwen_tools_prompt(false, vision) :
                           glm ? agent_build_glm_tools_prompt(false, vision) :
                                 agent_build_dsml_tools_prompt(false, vision);
            AGENT_TEST_ASSERT((strstr(prompt, "view_image") != NULL) == vision);
            AGENT_TEST_ASSERT(strstr(prompt, "POSIX extended") && strstr(prompt, "128 KiB"));
            AGENT_TEST_ASSERT(strstr(prompt, "&amp;lt;/"));
            char name[64];
            snprintf(name, sizeof(name), "prompt-%s-%d.txt", glm == 2 ? "qwen" : glm ? "glm" : "dsml", vision);
            test_fixture(name, prompt, strlen(prompt));
            free(prompt);
        }
    }
}

/* Model-free real-PTY driver for tests/ds4_agent_terminal_test.py. */
static int test_terminal_driver(void) {
    agent_editor ed = {0};
    linenoiseSetMultiLine(1);
    if (editor_start(&ed, "ds4-agent> ", "ready", NULL)) return 2;
    double start = now_sec(), next = start;
    char *answer = NULL;
    unsigned tick = 0;
    while (now_sec() - start < 10 && !answer) {
        struct pollfd pfd = {.fd = STDIN_FILENO, .events = POLLIN};
        poll(&pfd, 1, 10);
        if (pfd.revents & POLLIN) editor_read_stdin(&ed);
        while (linenoiseEditQueuedInput(&ed.edit)) {
            char *line = linenoiseEditFeed(&ed.edit);
            if (line == linenoiseEditMore) continue;
            if (line) answer = line;
            else answer = xstrdup("<input error>");
            break;
        }
        if (now_sec() >= next) {
            char status[80];
            snprintf(status, sizeof(status), "generation %u", ++tick);
            if (tick % 4 == 0) {
                const char output[] = "model output \xe4\xb8\xad\n";
                editor_write_async(&ed, output, sizeof(output) - 1, "ds4-agent> ", status, false);
            } else editor_set_prompt_status(&ed, "ds4-agent> ", status);
            next = now_sec() + 0.05;
        }
    }
    editor_stop(&ed);
    editor_restore_terminal_layout(&ed);
    if (!answer) return 3;
    printf("\nRESULT:");
    for (size_t i = 0; i < strlen(answer); i++) printf("%02x", (unsigned char)answer[i]);
    puts("");
    free(answer);
    return 0;
}

static void test_observation_error_is_not_context_exhaustion(void) {
    agent_worker worker = {0};
    ds4_tokens_push(&worker.transcript, 42);
    agent_tool_observation observation;
    agent_tool_observation_init(&observation);
    agent_tool_observation_puts(&observation, "image result");
    ds4_vision_embedding invalid = {0};
    agent_tool_observation_add_image(&observation, &invalid);
    char err[160] = {0};
    int count = -1;
    AGENT_TEST_ASSERT(agent_tool_observation_fits(&worker, &observation, 16,
                                                 &count, err, sizeof(err)) == -1);
    AGENT_TEST_ASSERT(strstr(err, "invalid image observation") != NULL);
    AGENT_TEST_ASSERT(count == -1);
    AGENT_TEST_ASSERT(worker.transcript.len == 1 && worker.transcript.v[0] == 42);
    agent_tool_observation_free(&observation);
    ds4_tokens_free(&worker.transcript);
}

static void test_compaction_thinking(void) {
    enum { OPEN = 256, CLOSE = 257 };
    agent_compact_output out = {.think_start = OPEN, .think_end = CLOSE};
    int budget = agent_compact_summary_budget(4096);

    /* A whole summary's worth of reasoning must leave the budget intact. */
    AGENT_TEST_ASSERT(!agent_compact_keep_token(&out, OPEN));
    for (int i = 0; i < budget; i++)
        AGENT_TEST_ASSERT(!agent_compact_keep_token(&out, 'x'));
    AGENT_TEST_ASSERT(out.thinking && out.visible == 0);
    AGENT_TEST_ASSERT(!agent_compact_keep_token(&out, CLOSE));
    AGENT_TEST_ASSERT(!out.thinking && out.hidden == budget + 2);

    /* Only native controls open a block. Literal text and summary tokens on
     * either side of a second block must survive. */
    int tokens[] = {'[', 'T', 'H', 'I', 'N', 'K', ']', OPEN, 'x', CLOSE, '!'};
    char text[sizeof(tokens) / sizeof(tokens[0]) + 1] = {0};
    int n = 0;
    for (size_t i = 0; i < sizeof(tokens) / sizeof(tokens[0]); i++) {
        if (agent_compact_keep_token(&out, tokens[i])) text[n++] = (char)tokens[i];
    }
    AGENT_TEST_ASSERT(!strcmp(text, "[THINK]!"));
    AGENT_TEST_ASSERT(out.visible == n && out.hidden == budget + 5);
}

static void test_tool_headroom(void) {
    /* At 102667 tokens the old 85% threshold let the agent start a
     * 24k-token call after a 14k-token one, then throw it away. */
    int ctx = 131072, remaining = ctx - 102667;
    AGENT_TEST_ASSERT(agent_tool_headroom(ctx, 14282, INT_MAX, 4500) > remaining);
    AGENT_TEST_ASSERT(agent_tool_headroom(ctx, 100, INT_MAX, 4500) == 4700);
    AGENT_TEST_ASSERT(agent_tool_headroom(ctx, 14282, 512, 4500) == 5012);
    AGENT_TEST_ASSERT(agent_tool_headroom(ctx, INT_MAX, INT_MAX, 4500) == ctx / 4);
    AGENT_TEST_ASSERT(agent_tool_headroom(4096, 2000, INT_MAX, 1100) == 1100);
    AGENT_TEST_ASSERT(agent_tool_headroom(ctx, 0, INT_MAX, 4500) == 4500);
}

static void test_compaction_boundaries(void) {
    agent_dsml_parser parser = {.state = AGENT_DSML_SEARCH};
    agent_stream_renderer stream = {.parser = &parser};
    AGENT_TEST_ASSERT(!agent_stream_compaction_needs_lookahead(&stream));
    stream.pending_len = 1;
    AGENT_TEST_ASSERT(agent_stream_compaction_needs_lookahead(&stream));
    stream.pending_len = 0;
    stream.dsml_start_len = 1;
    AGENT_TEST_ASSERT(agent_stream_compaction_needs_lookahead(&stream));
    stream.dsml_active = true;
    AGENT_TEST_ASSERT(!agent_stream_compaction_needs_lookahead(&stream));
    stream.dsml_active = false;
    parser.state = AGENT_DSML_PARAM_VALUE;
    AGENT_TEST_ASSERT(!agent_stream_compaction_needs_lookahead(&stream));
    int user = 42, assistant = 43, wrapped[] = {71, 72};
    agent_chat_headers h = {0};
    h.header[AGENT_ROLE_USER] = (ds4_tokens){.v = &user, .len = 1};
    h.header[AGENT_ROLE_ASSISTANT] = (ds4_tokens){.v = &assistant, .len = 1};
    h.wrapped_tool = (ds4_tokens){.v = wrapped, .len = 2};
    int data[1000] = {0};
    ds4_tokens tokens = {.v = data, .len = 1000};
    AGENT_TEST_ASSERT(agent_compact_tail_budget(131072) == 13107);
    AGENT_TEST_ASSERT(agent_compact_tail_budget(1000000) == 50000);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 900);
    data[850] = user;
    data[893] = assistant;
    data[998] = user;
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 850);
    memset(data, 0, sizeof(data));
    data[799] = user;
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 900);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 850, 100, &h) == 850);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 950, 1000, 100, &h) == 950);

    /* A long DeepSeek turn with many intervening user-wrapped tool results.
     * Both the result at the target and the one at the end need their calls. */
    for (int i = 810; i < 980; i += 40) {
        data[i] = assistant;
        data[i+10] = user;
        memcpy(data + i+11, wrapped, sizeof(wrapped));
    }
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 890);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 885, 100, &h) == 850);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 75, &h) == 930);
    memset(data, 0, sizeof(data));
    int chatml[] = {50, 51, 52};
    ds4_tokens header = {.v = chatml, .len = 3};
    h.header[AGENT_ROLE_USER] = header;
    memcpy(data + 875, chatml, sizeof(chatml));
    data[945] = data[999] = chatml[0]; /* another role and a truncated header */
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 875);
    AGENT_TEST_ASSERT(agent_role_at(&h, data + 875, 3) == AGENT_ROLE_USER);
    AGENT_TEST_ASSERT(agent_role_at(&h, data + 999, 1) == AGENT_ROLE_OTHER);
    memcpy(data + 895, chatml, sizeof(chatml));
    memcpy(data + 898, wrapped, sizeof(wrapped));
    data[917] = assistant;
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 917);
    memset(data, 0, sizeof(data));
    int end = 60;
    h.mistral_result_end = (ds4_tokens){.v = &end, .len = 1};
    data[899] = assistant; /* [/INST] is part of the user turn. */
    data[912] = end;
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 913);
    agent_history_message history[] = {{.role=AGENT_ROLE_ASSISTANT}, {.role=AGENT_ROLE_TOOL},
                                       {.role=AGENT_ROLE_USER}, {.role=AGENT_ROLE_TOOL}};
    bool tool_only;
    AGENT_TEST_ASSERT(agent_history_start(history, 4, 1, &tool_only) == 2 && !tool_only);
    AGENT_TEST_ASSERT(agent_history_start(history, 2, 1, &tool_only) == 0 && tool_only);
    h = (agent_chat_headers){0};
    h.header[AGENT_ROLE_ASSISTANT] = header;
    memcpy(data + 875, chatml, sizeof(chatml));
    memcpy(data + 930, chatml, sizeof(chatml));
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 100, &h) == 875);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 1000, 80, &h) == 930);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 910, 80, &h) == 875);
    AGENT_TEST_ASSERT(agent_compact_tail_boundary(&tokens, 100, 850, 100, &h) == 850);
    AGENT_TEST_ASSERT(agent_compact_summary_budget(4096) == 512);
    AGENT_TEST_ASSERT(agent_compact_summary_budget(100000) == 4096);
    AGENT_TEST_ASSERT(agent_compact_summary_budget(1024) == 256);
    ds4_vision_span spans[2] = {
        {.token_start = 100, .embedding = {.token_count = 50}},
        {.token_start = 200, .embedding = {.token_count = 30}},
    };
    for (int glm = 0; glm <= 1; glm++) {
        for (int pos = 0; pos < 260; pos++) {
            int expected = pos;
            for (size_t i = 0; i < 2; i++) {
                int start = (int)spans[i].token_start - glm;
                int end = (int)(spans[i].token_start + spans[i].embedding.token_count) + glm;
                if (pos > start && pos < end) expected = start;
            }
            AGENT_TEST_ASSERT(agent_compact_image_boundary(spans, 2, glm, pos) == expected);
        }
    }
    AGENT_TEST_ASSERT(agent_compact_image_boundary(NULL, 0, false, 77) == 77);
}

static int test_v41_thinking(const char *model) {
    ds4_engine_options opt = {.model_path = model, .backend = DS4_BACKEND_METAL,
        .ssd_streaming = true, .ssd_streaming_cache_experts = 512,
        .context_size = 256, .power_percent = 100};
    agent_config cfg = {.gen = {.ctx_size = 256, .think_mode = DS4_THINK_HIGH}};
    agent_worker w = {.cfg = &cfg, .initialized = true,
        .wake_fd = {-1, -1}, .status = {.state = AGENT_WORKER_IDLE}};
    pthread_mutex_init(&w.mu, NULL);
    AGENT_TEST_ASSERT(ds4_engine_open(&w.engine, &opt) == 0);
    if (!w.engine) return 1;
    AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 256) == 0);
    if (!w.session) { ds4_engine_close(w.engine); return 1; }
    /* Simulate a restored session whose effort differs from the CLI default. */
    agent_numeric_think_prefix(w.engine, DS4_THINK_MAX, &w.transcript);
    ds4_tokens suffix = {0};
    ds4_tokenize_text(w.engine, "System text.\n\n", &suffix);
    ds4_chat_append_message(w.engine, &suffix, "user", "Hello");
    ds4_chat_append_message(w.engine, &suffix, "assistant", "Hello again.");
    const int first_image_offset = w.transcript.len;
    for (int i = 0; i < suffix.len; i++) ds4_tokens_push(&w.transcript, suffix.v[i]);
    w.images = calloc(1, sizeof(*w.images));
    w.image_count = 1;
    w.images[0].token_start = (uint32_t)first_image_offset;
    const int levels[] = {25, 0, 100, 1, 75, 75, 0};
    for (size_t i = 0; i < sizeof(levels) / sizeof(*levels); i++) {
        char err[160] = {0};
        AGENT_TEST_ASSERT(ds4_session_sync(w.session, &w.transcript, err, sizeof(err)) == 0);
        const int before = w.transcript.len;
        w.requested_think = (ds4_think_mode)(DS4_THINK_LEVEL_BASE + levels[i]);
        const bool changed = effective_think_mode(&cfg) != w.requested_think;
        w.think_requested = true;
        AGENT_TEST_ASSERT(!worker_is_idle(&w));
        AGENT_TEST_ASSERT(!worker_submit(&w, "must wait"));
        worker_apply_requested_think(&w);
        AGENT_TEST_ASSERT(worker_is_idle(&w));
        AGENT_TEST_ASSERT(ds4_session_pos(w.session) == (changed ? 0 : before));
        ds4_tokens expected = {0};
        agent_numeric_think_prefix(w.engine, w.requested_think, &expected);
        AGENT_TEST_ASSERT(w.images[0].token_start == (uint32_t)expected.len);
        for (int j = 0; j < suffix.len; j++) ds4_tokens_push(&expected, suffix.v[j]);
        AGENT_TEST_ASSERT(w.transcript.len == expected.len &&
                           ds4_tokens_starts_with(&w.transcript, &expected));
        ds4_tokens_free(&expected);
    }
    cfg.gen.raw_prompt = true;
    w.requested_think = DS4_THINK_MAX;
    worker_apply_requested_think(&w);
    AGENT_TEST_ASSERT(ds4_think_mode_level(cfg.gen.think_mode) == 0);
    AGENT_TEST_ASSERT(strstr(w.out, "requires a V4.1 chat session"));
    cfg.gen.raw_prompt = false;
    while (w.transcript.len < 250) ds4_tokens_push(&w.transcript, ds4_token_eos(w.engine));
    worker_apply_requested_think(&w);
    AGENT_TEST_ASSERT(ds4_think_mode_level(cfg.gen.think_mode) == 0 && w.transcript.len == 250);
    AGENT_TEST_ASSERT(strstr(w.out, "no context room"));
    free(w.out); free(w.images);
    ds4_tokens_free(&suffix); ds4_tokens_free(&w.transcript);
    ds4_session_free(w.session); ds4_engine_close(w.engine);
    pthread_mutex_destroy(&w.mu);
    puts("V4.1 agent thinking levels, restored prefix, cache invalidation: done");
    return agent_test_failures ? 1 : 0;
}

static void test_qwen_tool_syntax(void) {
    const char text[] =
        "<think>Plan.</think>\n<tool_call>\n<function=list>\n"
        "<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
    for (size_t split = 0; split < sizeof(text); split++) {
        char *first = xstrndup(text, split);
        const char *chunks[] = {first, text + split};
        agent_dsml_parser p;
        char *out = agent_test_stream_capture(AGENT_TOOL_SYNTAX_QWEN, chunks, 2, &p, NULL);
        AGENT_TEST_ASSERT(p.state == AGENT_DSML_DONE && p.calls.len == 1);
        if (p.calls.len == 1) AGENT_TEST_ASSERT(!strcmp(p.calls.v[0].name, "list"));
        free(first);
        free(out);
        agent_dsml_parser_free(&p);
    }
    AGENT_TEST_ASSERT(agent_syntax_is_xml_tool_call(AGENT_TOOL_SYNTAX_QWEN));
    AGENT_TEST_ASSERT(agent_syntax_is_xml_tool_call(AGENT_TOOL_SYNTAX_GLM));
    AGENT_TEST_ASSERT(!agent_syntax_is_xml_tool_call(AGENT_TOOL_SYNTAX_DSML41));
    AGENT_TEST_ASSERT(!agent_syntax_is_xml_tool_call(AGENT_TOOL_SYNTAX_DSML));
}

static void test_v41_tool_syntax(void) {
    const char text[] =
        "<think>Plan.</think>\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"write\">\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">a.txt</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"content\" string=\"true\">x </think> "
        "&lt;/｜DSML｜ parameter> &amp;lt;/｜DSML｜ parameter></｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"list\">\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">.</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const char expected[] = "x </think> </｜DSML｜ parameter> &lt;/｜DSML｜ parameter>";
    for (size_t split = 0; split < sizeof(text); split++) {
        char *first = xstrndup(text, split);
        const char *chunks[] = {first, text + split};
        agent_dsml_parser p;
        char *out = agent_test_stream_capture(AGENT_TOOL_SYNTAX_DSML41, chunks, 2, &p, NULL);
        AGENT_TEST_ASSERT(p.state == AGENT_DSML_DONE && p.calls.len == 2);
        if (p.state != AGENT_DSML_DONE || p.calls.len != 2) {
            fprintf(stderr, "V4.1 split=%zu state=%d calls=%d error=%s raw=%s\n",
                    split, p.state, p.calls.len, p.error, p.raw ? p.raw : "(none)");
            free(first); free(out); agent_dsml_parser_free(&p);
            break;
        }
        if (p.calls.len == 2) {
            AGENT_TEST_ASSERT(!strcmp(p.calls.v[0].name, "write"));
            AGENT_TEST_ASSERT(!strcmp(agent_tool_arg_value(&p.calls.v[0], "path"), "a.txt"));
            AGENT_TEST_ASSERT(!strcmp(agent_tool_arg_value(&p.calls.v[0], "content"), expected));
            AGENT_TEST_ASSERT(!strcmp(p.calls.v[1].name, "list"));
        }
        AGENT_TEST_ASSERT(!strstr(out, "<｜DSML｜ calls>"));
        AGENT_TEST_ASSERT(p.raw && strstr(p.raw, "<｜DSML｜ calls>") == p.raw);
        free(first); free(out); agent_dsml_parser_free(&p);
    }
    const char *inside[] = {"<think><｜DSML｜ calls><｜DSML｜ invoke name=\"list\">"
        "</｜DSML｜ invoke></｜DSML｜ calls></think>Done"};
    agent_dsml_parser p;
    bool early = false;
    char *out = agent_test_stream_capture(AGENT_TOOL_SYNTAX_DSML41, inside, 1, &p, &early);
    AGENT_TEST_ASSERT(early && p.calls.len == 0 && strstr(out, "tool call ignored"));
    free(out); agent_dsml_parser_free(&p);
    for (int upto = 0; upto < 2; upto++) {
        char *old = agent_build_dsml_tools_prompt(upto, false);
        char *prompt = agent_dsml41_tools_prompt(old);
        AGENT_TEST_ASSERT(strstr(prompt, "<｜DSML｜ calls>"));
        AGENT_TEST_ASSERT(strstr(prompt, "&amp;lt;/｜DSML｜ parameter>"));
        AGENT_TEST_ASSERT(!strstr(prompt, "｜DSML｜tool_calls") &&
                           !strstr(prompt, "｜DSML｜invoke") &&
                           !strstr(prompt, "｜DSML｜parameter"));
        free(old); free(prompt);
    }
}

/* Model-backed regression: save an unsynchronizable transcript, then rebuild
 * it in a larger context using the normal stripped-session loader. */
static int test_full_context_save(const char *model) {
    ds4_engine_options opt = {.model_path = model, .backend = default_backend(),
        .context_size = 512, .power_percent = 100};
    agent_config cfg = {.gen = {.ctx_size = 256}, .non_interactive = true};
    agent_worker w = {.cfg = &cfg, .initialized = true, .user_activity = true,
        .wake_fd = {-1, -1}, .status = {.state = AGENT_WORKER_IDLE}};
    pthread_mutex_init(&w.mu, NULL);
    char dir[] = "/tmp/ds4-agent-full-save-XXXXXX";
    AGENT_TEST_ASSERT(mkdtemp(dir) != NULL);
    w.cache_dir = dir;
    w.session_title = xstrdup("Full transcript recovery");
    w.session_created_at = 123456;
    AGENT_TEST_ASSERT(ds4_engine_open(&w.engine, &opt) == 0);
    if (!w.engine) return 1;
    ds4_tokens complete = {0};
    ds4_chat_begin(w.engine, &complete);
    const char *spelling = ds4_engine_is_deepseek41(w.engine) ? "<｜User｜>" :
                           ds4_engine_is_qwen4(w.engine) ? "<|im_start|>" :
                           "<|user|>";
    char spelled[128];
    snprintf(spelled, sizeof(spelled), "keep %s as text", spelling);
    ds4_chat_append_message(w.engine, &complete, "user", spelled);
    for (int i = 0; i < 60; i++)
        ds4_chat_append_message(w.engine, &complete, "user", "Explain the colors of a rainbow.");
    AGENT_TEST_ASSERT(complete.len > 257);
    for (int length = 256; length <= 257; length++) {
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 256) == 0);
        if (!w.session) break;
        ds4_tokens slice = complete;
        slice.len = length;
        ds4_tokens_copy(&w.transcript, &slice);
        w.session_dirty = true;
        char err[256] = {0}, sha[41];
        int saved_tokens = 0;
        AGENT_TEST_ASSERT(agent_worker_save_session_now(&w, sha, &saved_tokens, err, sizeof(err)));
        AGENT_TEST_ASSERT(saved_tokens == length && !w.session_dirty);
        AGENT_TEST_ASSERT(ds4_session_pos(w.session) == 0);
        char *path = agent_kv_path_for_sha(dir, sha);
        FILE *fp = fopen(path, "rb");
        AGENT_TEST_ASSERT(fp != NULL);
        if (!fp) { free(path); ds4_session_free(w.session); w.session = NULL; break; }
        ds4_kvstore_entry hdr = {0};
        uint32_t text_bytes = 0;
        AGENT_TEST_ASSERT(ds4_kvstore_read_header(fp, &hdr, &text_bytes));
        AGENT_TEST_ASSERT(hdr.payload_bytes == 0 && hdr.tokens == (uint32_t)length);
        char *text = NULL, *title = NULL;
        AGENT_TEST_ASSERT(agent_kv_read_text(fp, text_bytes, &text, err, sizeof(err)));
        AGENT_TEST_ASSERT(agent_kv_read_title_trailer(fp, &hdr, &title, err, sizeof(err)));
        AGENT_TEST_ASSERT(title && !strcmp(title, w.session_title));
        AGENT_TEST_ASSERT(hdr.ext_flags & DS4_KVSTORE_EXT_AGENT_TOKENS);
        ds4_tokens trailer = {0};
        AGENT_TEST_ASSERT(agent_kv_read_token_trailer(
                fp, &hdr, true, &trailer,
                ds4_engine_vocab_size(w.engine),
                (uint8_t)ds4_engine_model_id(w.engine), err, sizeof(err)) ==
            AGENT_KV_TRAILER_PRESENT);
        AGENT_TEST_ASSERT(trailer.len == w.transcript.len &&
                          !memcmp(trailer.v, w.transcript.v,
                                  sizeof(trailer.v[0]) * (size_t)trailer.len));
        ds4_tokens_free(&trailer);
        fclose(fp);

        /* A legacy file without the token trailer is rebuilt from text; accept
         * it only when the unmasked rebuild still matches the header count. */
        char old_path[PATH_MAX];
        snprintf(old_path, sizeof(old_path), "%s.old", path);
        FILE *old_fp = fopen(old_path, "wb");
        AGENT_TEST_ASSERT(old_fp != NULL);
        uint8_t old_h[DS4_KVSTORE_FIXED_HEADER];
        ds4_kvstore_fill_header(old_h, hdr.model_id, hdr.quant_bits, hdr.reason,
                                hdr.ext_flags & ~DS4_KVSTORE_EXT_AGENT_TOKENS,
                                hdr.tokens, hdr.hits, hdr.ctx_size,
                                hdr.created_at, hdr.last_used, 0);
        uint8_t old_tb[4];
        ds4_kvstore_le_put32(old_tb, text_bytes);
        const bool old_ok =
            fwrite(old_h, 1, sizeof(old_h), old_fp) == sizeof(old_h) &&
            fwrite(old_tb, 1, sizeof(old_tb), old_fp) == sizeof(old_tb) &&
            fwrite(text, 1, text_bytes, old_fp) == text_bytes &&
            agent_kv_write_title_trailer(old_fp, w.session_title, err, sizeof(err)) &&
            fflush(old_fp) == 0;
        AGENT_TEST_ASSERT(old_ok);
        fclose(old_fp);
        ds4_session_free(w.session);
        w.session = NULL;
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 512) == 0);
        ds4_tokens old_restored = {0};
        agent_kv_session_meta old_meta = {0};
        char old_err[256] = {0};
        AGENT_TEST_ASSERT(!agent_kv_load_path(&w, old_path, sha, NULL, 0,
                                              &old_restored, &old_meta,
                                              old_err, sizeof(old_err)));
        AGENT_TEST_ASSERT(strstr(old_err, "no token trailer") != NULL);
        ds4_tokens_free(&old_restored);
        agent_kv_session_meta_free(&old_meta);
        ds4_session_free(w.session); w.session = NULL;
        unlink(old_path);

        size_t expected_len = 0;
        char *expected = ds4_kvstore_render_tokens_text(w.engine, &w.transcript, &expected_len);
        AGENT_TEST_ASSERT(text && expected && text_bytes == expected_len && !strcmp(text, expected));
        free(expected); free(text); free(title);
        ds4_session_free(w.session);
        w.session = NULL;
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 512) == 0);
        cfg.gen.ctx_size = 512;
        ds4_tokens restored = {0};
        agent_kv_session_meta meta = {0};
        AGENT_TEST_ASSERT(agent_kv_load_path(&w, path, sha, NULL, 0, &restored, &meta, err, sizeof(err)));
        AGENT_TEST_ASSERT(agent_tokens_equal(&w.transcript, &restored));
        AGENT_TEST_ASSERT(meta.created_at == w.session_created_at && meta.title && !strcmp(meta.title, w.session_title));
        ds4_token_score score;
        AGENT_TEST_ASSERT(ds4_session_top_logprobs(w.session, &score, 1) == 1);
        agent_kv_session_meta_free(&meta);
        ds4_tokens_free(&restored);
        ds4_tokens_free(&w.transcript);
        ds4_session_free(w.session); w.session = NULL;
        cfg.gen.ctx_size = 256;
        unlink(path); free(path);
    }
    /* Realistic assistant turn: the agent appends the assistant prefix and
     * pushes the generated tokens directly (DSML tokens are control tokens),
     * so use the rendered-chat tokenizer here rather than treating the turn as
     * one BPE content string. */
    {
        ds4_tokens normal = {0};
        ds4_chat_begin(w.engine, &normal);
        ds4_chat_append_message(w.engine, &normal, "system", "You are terse.");
        ds4_chat_append_message(w.engine, &normal, "user", "Read the file.");
        ds4_chat_append_assistant_prefix(w.engine, &normal, DS4_THINK_NONE);
        ds4_tokens atext = {0};
        ds4_tokenize_rendered_chat(w.engine,
            "Let me inspect it.\n<｜DSML｜tool_calls>\n<｜DSML｜ invoke name=\"read\">\n"
            "<｜DSML｜ parameter name=\"path\">/tmp/a.txt</parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>", &atext);
        for (int i = 0; i < atext.len; i++) ds4_tokens_push(&normal, atext.v[i]);
        ds4_tokens_free(&atext);
        if (agent_tool_syntax_assistant_turn_uses_eos(
                agent_tool_syntax_for_engine(w.engine)))
            ds4_tokens_push(&normal, ds4_token_eos(w.engine));
        ds4_chat_append_message(w.engine, &normal, "tool", "a.txt\nb.txt");

        size_t ntext_len = 0;
        char *ntext = ds4_kvstore_render_tokens_text(w.engine, &normal, &ntext_len);
        ds4_tokens nrebuilt = {0};
        ds4_tokenize_rendered_chat(w.engine, ntext, &nrebuilt);
        const int same = normal.len == nrebuilt.len &&
            (normal.len == 0 ||
             !memcmp(normal.v, nrebuilt.v, sizeof(normal.v[0]) * (size_t)normal.len));
        fprintf(stderr, "agent normal rebuild live=%d rebuilt=%d equal=%d\n",
                normal.len, nrebuilt.len, same);
        AGENT_TEST_ASSERT(same);
        free(ntext);
        ds4_tokens_free(&nrebuilt);
        ds4_tokens_free(&normal);
    }

    /* Strip the payload from a normal saved session: the header count and
     * token trailer must survive, and a reload must reproduce the transcript. */
    {
        ds4_tokens slice = complete;
        slice.len = 100;
        ds4_tokens_copy(&w.transcript, &slice);
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 256) == 0);
        cfg.gen.ctx_size = 256;
        w.session_dirty = true;
        char strip_err[256] = {0};
        char strip_sha[41];
        int strip_tokens = 0;
        AGENT_TEST_ASSERT(agent_worker_save_session_now(&w, strip_sha, &strip_tokens,
                                                       strip_err, sizeof(strip_err)));
        AGENT_TEST_ASSERT(strip_tokens == 100);

        char *strip_path = agent_kv_path_for_sha(dir, strip_sha);
        FILE *sf = fopen(strip_path, "rb");
        AGENT_TEST_ASSERT(sf != NULL);
        ds4_kvstore_entry shdr = {0};
        uint32_t stext_bytes = 0;
        char *stext = NULL, *stitle = NULL;
        AGENT_TEST_ASSERT(ds4_kvstore_read_header(sf, &shdr, &stext_bytes));
        AGENT_TEST_ASSERT(agent_kv_read_text(sf, stext_bytes, &stext, strip_err, sizeof(strip_err)));
        AGENT_TEST_ASSERT(agent_kv_read_title_trailer(sf, &shdr, &stitle, strip_err, sizeof(strip_err)));
        AGENT_TEST_ASSERT(shdr.payload_bytes > 0);
        AGENT_TEST_ASSERT(shdr.tokens == 100);
        AGENT_TEST_ASSERT(shdr.ext_flags & DS4_KVSTORE_EXT_AGENT_TOKENS);
        ds4_tokens strailer = {0};
        AGENT_TEST_ASSERT(agent_kv_read_token_trailer(
                sf, &shdr, true, &strailer,
                ds4_engine_vocab_size(w.engine),
                (uint8_t)ds4_engine_model_id(w.engine), strip_err, sizeof(strip_err)) ==
            AGENT_KV_TRAILER_PRESENT);
        AGENT_TEST_ASSERT(strailer.len == w.transcript.len &&
                          !memcmp(strailer.v, w.transcript.v,
                                  sizeof(strailer.v[0]) * (size_t)strailer.len));
        ds4_tokens_free(&strailer);
        fclose(sf);
        free(stext); free(stitle);

        char stripped_sha[41];
        uint32_t stripped_tokens = 0;
        AGENT_TEST_ASSERT(agent_worker_strip_session(&w, strip_sha, stripped_sha,
                                                    &stripped_tokens, strip_err,
                                                    sizeof(strip_err)));
        AGENT_TEST_ASSERT(stripped_tokens == 100);
        AGENT_TEST_ASSERT(!strcmp(stripped_sha, strip_sha));

        sf = fopen(strip_path, "rb");
        AGENT_TEST_ASSERT(sf != NULL);
        ds4_kvstore_entry thdr = {0};
        uint32_t ttext_bytes = 0;
        char *ttext = NULL, *ttitle = NULL;
        AGENT_TEST_ASSERT(ds4_kvstore_read_header(sf, &thdr, &ttext_bytes));
        AGENT_TEST_ASSERT(agent_kv_read_text(sf, ttext_bytes, &ttext, strip_err, sizeof(strip_err)));
        AGENT_TEST_ASSERT(agent_kv_read_title_trailer(sf, &thdr, &ttitle, strip_err, sizeof(strip_err)));
        AGENT_TEST_ASSERT(thdr.payload_bytes == 0);
        AGENT_TEST_ASSERT(thdr.tokens == 100);
        AGENT_TEST_ASSERT(thdr.ext_flags & DS4_KVSTORE_EXT_AGENT_TOKENS);
        ds4_tokens ttrailer = {0};
        AGENT_TEST_ASSERT(agent_kv_read_token_trailer(
                sf, &thdr, true, &ttrailer,
                ds4_engine_vocab_size(w.engine),
                (uint8_t)ds4_engine_model_id(w.engine), strip_err, sizeof(strip_err)) ==
            AGENT_KV_TRAILER_PRESENT);
        AGENT_TEST_ASSERT(ttrailer.len == w.transcript.len &&
                          !memcmp(ttrailer.v, w.transcript.v,
                                  sizeof(ttrailer.v[0]) * (size_t)ttrailer.len));
        ds4_tokens_free(&ttrailer);
        fclose(sf);
        free(ttext); free(ttitle);

        ds4_session_free(w.session); w.session = NULL;
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 512) == 0);
        cfg.gen.ctx_size = 512;
        ds4_tokens srestored = {0};
        agent_kv_session_meta smeta = {0};
        AGENT_TEST_ASSERT(agent_kv_load_path(&w, strip_path, stripped_sha, NULL, 0,
                                             &srestored, &smeta, strip_err,
                                             sizeof(strip_err)));
        AGENT_TEST_ASSERT(agent_tokens_equal(&w.transcript, &srestored));
        agent_kv_session_meta_free(&smeta);
        ds4_tokens_free(&srestored);
        ds4_tokens_free(&w.transcript);
        ds4_session_free(w.session); w.session = NULL;
        unlink(strip_path);
        free(strip_path);
    }

    /* A file stripped by an older agent keeps the AGENT_TOKENS flag but has
     * no trailer.  A benign transcript must still load through the legacy
     * rebuild + count check instead of failing as a truncated trailer. */
    {
        ds4_tokens benign = {0};
        ds4_chat_begin(w.engine, &benign);
        ds4_chat_append_message(w.engine, &benign, "system", "You are terse.");
        ds4_chat_append_message(w.engine, &benign, "user", "Say hello.");
        ds4_chat_append_message(w.engine, &benign, "assistant", "Hello.");
        ds4_tokens_copy(&w.transcript, &benign);
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 8) == 0);
        cfg.gen.ctx_size = 8;
        w.session_dirty = true;
        char ben_err[256] = {0}, ben_sha[41];
        int ben_tokens = 0;
        AGENT_TEST_ASSERT(agent_worker_save_session_now(&w, ben_sha, &ben_tokens,
                                                       ben_err, sizeof(ben_err)));
        AGENT_TEST_ASSERT(ben_tokens == benign.len);
        char *ben_path = agent_kv_path_for_sha(dir, ben_sha);
        FILE *bf = fopen(ben_path, "rb");
        AGENT_TEST_ASSERT(bf != NULL);
        ds4_kvstore_entry bhdr = {0};
        uint32_t btext_bytes = 0;
        char *btext = NULL, *btitle = NULL;
        AGENT_TEST_ASSERT(ds4_kvstore_read_header(bf, &bhdr, &btext_bytes));
        AGENT_TEST_ASSERT(agent_kv_read_text(bf, btext_bytes, &btext, ben_err, sizeof(ben_err)));
        AGENT_TEST_ASSERT(agent_kv_read_title_trailer(bf, &bhdr, &btitle, ben_err, sizeof(ben_err)));
        AGENT_TEST_ASSERT(bhdr.payload_bytes == 0);
        fclose(bf);
        /* Rewrite without the trailer, keeping the stale flag. */
        bf = fopen(ben_path, "wb");
        AGENT_TEST_ASSERT(bf != NULL);
        uint8_t bh[DS4_KVSTORE_FIXED_HEADER];
        ds4_kvstore_fill_header(bh, bhdr.model_id, bhdr.quant_bits, bhdr.reason,
                                bhdr.ext_flags, bhdr.tokens, bhdr.hits, bhdr.ctx_size,
                                bhdr.created_at, bhdr.last_used, 0);
        uint8_t btb[4];
        ds4_kvstore_le_put32(btb, btext_bytes);
        AGENT_TEST_ASSERT(fwrite(bh, 1, sizeof(bh), bf) == sizeof(bh));
        AGENT_TEST_ASSERT(fwrite(btb, 1, sizeof(btb), bf) == sizeof(btb));
        AGENT_TEST_ASSERT(fwrite(btext, 1, btext_bytes, bf) == btext_bytes);
        AGENT_TEST_ASSERT(agent_kv_write_title_trailer(bf, btitle, ben_err, sizeof(ben_err)));
        AGENT_TEST_ASSERT(fclose(bf) == 0);
        ds4_session_free(w.session);
        w.session = NULL;
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 512) == 0);
        cfg.gen.ctx_size = 512;
        ds4_tokens brestored = {0};
        agent_kv_session_meta bmeta = {0};
        AGENT_TEST_ASSERT(agent_kv_load_path(&w, ben_path, ben_sha, NULL, 0,
                                             &brestored, &bmeta, ben_err,
                                             sizeof(ben_err)));
        AGENT_TEST_ASSERT(agent_tokens_equal(&w.transcript, &brestored));
        agent_kv_session_meta_free(&bmeta);
        ds4_tokens_free(&brestored);
        /* The stale-flag file can be stripped; the new header must drop the
         * flag because there is no trailer to preserve. */
        char stripped_ben_sha[41];
        uint32_t stripped_ben_tokens = 0;
        AGENT_TEST_ASSERT(agent_worker_strip_session(
                &w, ben_sha, stripped_ben_sha, &stripped_ben_tokens,
                ben_err, sizeof(ben_err)));
        AGENT_TEST_ASSERT(stripped_ben_tokens == bhdr.tokens);
        AGENT_TEST_ASSERT(!strcmp(stripped_ben_sha, ben_sha));
        bf = fopen(ben_path, "rb");
        AGENT_TEST_ASSERT(bf != NULL);
        ds4_kvstore_entry shdr2 = {0};
        uint32_t stext2 = 0;
        AGENT_TEST_ASSERT(ds4_kvstore_read_header(bf, &shdr2, &stext2));
        AGENT_TEST_ASSERT(shdr2.payload_bytes == 0);
        AGENT_TEST_ASSERT(!(shdr2.ext_flags & DS4_KVSTORE_EXT_AGENT_TOKENS));
        AGENT_TEST_ASSERT(shdr2.tokens == bhdr.tokens);
        fclose(bf);
        ds4_session_free(w.session);
        w.session = NULL;
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 512) == 0);
        ds4_tokens srestored2 = {0};
        agent_kv_session_meta smeta2 = {0};
        AGENT_TEST_ASSERT(agent_kv_load_path(&w, ben_path, ben_sha, NULL, 0,
                                             &srestored2, &smeta2, ben_err,
                                             sizeof(ben_err)));
        AGENT_TEST_ASSERT(agent_tokens_equal(&w.transcript, &srestored2));
        agent_kv_session_meta_free(&smeta2);
        ds4_tokens_free(&srestored2);

        /* A partial trailer and a header without ids are corruption, not a
         * legacy file; the loader must fail instead of rebuilding. */
        char corrupt_path[PATH_MAX];
        snprintf(corrupt_path, sizeof(corrupt_path), "%s.corrupt", ben_path);
        static const uint8_t zeros8[8] = {0};
        bf = fopen(corrupt_path, "wb");
        AGENT_TEST_ASSERT(bf != NULL);
        uint8_t ch[DS4_KVSTORE_FIXED_HEADER];
        ds4_kvstore_fill_header(ch, bhdr.model_id, bhdr.quant_bits, bhdr.reason,
                                bhdr.ext_flags, bhdr.tokens, bhdr.hits, bhdr.ctx_size,
                                bhdr.created_at, bhdr.last_used, 0);
        uint8_t ctb[4];
        ds4_kvstore_le_put32(ctb, btext_bytes);
        AGENT_TEST_ASSERT(fwrite(ch, 1, sizeof(ch), bf) == sizeof(ch));
        AGENT_TEST_ASSERT(fwrite(ctb, 1, sizeof(ctb), bf) == sizeof(ctb));
        AGENT_TEST_ASSERT(fwrite(btext, 1, btext_bytes, bf) == btext_bytes);
        AGENT_TEST_ASSERT(agent_kv_write_title_trailer(bf, btitle, ben_err, sizeof(ben_err)));
        AGENT_TEST_ASSERT(fwrite(zeros8, 1, sizeof(zeros8), bf) == sizeof(zeros8));
        AGENT_TEST_ASSERT(fclose(bf) == 0);
        ds4_session_free(w.session);
        w.session = NULL;
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 512) == 0);
        ds4_tokens crestore = {0};
        agent_kv_session_meta cmeta = {0};
        char cerr[256] = {0};
        AGENT_TEST_ASSERT(!agent_kv_load_path(&w, corrupt_path, ben_sha, NULL, 0,
                                              &crestore, &cmeta, cerr,
                                              sizeof(cerr)));
        AGENT_TEST_ASSERT(cerr[0] != '\0');
        ds4_tokens_free(&crestore);
        agent_kv_session_meta_free(&cmeta);

        bf = fopen(corrupt_path, "wb");
        AGENT_TEST_ASSERT(bf != NULL);
        uint8_t th[AGENT_KV_TOKEN_HEADER];
        ds4_kvstore_le_put32(th, AGENT_KV_TOKEN_MAGIC);
        ds4_kvstore_le_put32(th + 4, AGENT_KV_TOKEN_VERSION);
        ds4_kvstore_le_put32(th + 8, bhdr.model_id);
        ds4_kvstore_le_put32(th + 12, bhdr.tokens);
        AGENT_TEST_ASSERT(fwrite(ch, 1, sizeof(ch), bf) == sizeof(ch));
        AGENT_TEST_ASSERT(fwrite(ctb, 1, sizeof(ctb), bf) == sizeof(ctb));
        AGENT_TEST_ASSERT(fwrite(btext, 1, btext_bytes, bf) == btext_bytes);
        AGENT_TEST_ASSERT(agent_kv_write_title_trailer(bf, btitle, ben_err, sizeof(ben_err)));
        AGENT_TEST_ASSERT(fwrite(th, 1, sizeof(th), bf) == sizeof(th));
        AGENT_TEST_ASSERT(fclose(bf) == 0);
        ds4_session_free(w.session);
        w.session = NULL;
        AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 512) == 0);
        ds4_tokens crestore2 = {0};
        agent_kv_session_meta cmeta2 = {0};
        char cerr2[256] = {0};
        AGENT_TEST_ASSERT(!agent_kv_load_path(&w, corrupt_path, ben_sha, NULL, 0,
                                              &crestore2, &cmeta2, cerr2,
                                              sizeof(cerr2)));
        AGENT_TEST_ASSERT(cerr2[0] != '\0');
        ds4_tokens_free(&crestore2);
        agent_kv_session_meta_free(&cmeta2);
        unlink(corrupt_path);

        free(btext);
        free(btitle);
        unlink(ben_path);
        free(ben_path);
        ds4_tokens_free(&w.transcript);
        ds4_tokens_free(&benign);
        ds4_session_free(w.session);
        w.session = NULL;
    }

    ds4_tokens_free(&complete);
    ds4_engine_close(w.engine);
    free(w.session_title);
    pthread_mutex_destroy(&w.mu);
    rmdir(dir);
    return agent_test_failures ? 1 : 0;
}

/* Model-backed real-session probe: generate actual tokens for a tool-call turn
 * and a tool-result continuation, save through the agent KV path, then remove
 * the token trailer/flag and compare the legacy text rebuild.  Prints the
 * counts instead of asserting the legacy result: the policy decision depends on
 * whether real sampled tokens are canonical under the rendered text. */
static int test_real_session_rebuild(const char *model) {
    ds4_engine_options opt = {.model_path = model, .backend = default_backend(),
        .context_size = 4096, .power_percent = 100};
    agent_config cfg = {.gen = {.ctx_size = 4096}, .non_interactive = true};
    agent_worker w = {.cfg = &cfg, .initialized = true, .user_activity = true,
        .wake_fd = {-1, -1}, .status = {.state = AGENT_WORKER_IDLE}};
    pthread_mutex_init(&w.mu, NULL);
    char dir[] = "/tmp/ds4-agent-real-XXXXXX";
    AGENT_TEST_ASSERT(mkdtemp(dir) != NULL);
    w.cache_dir = xstrdup(dir);
    w.session_title = xstrdup("Real tool session");
    w.session_created_at = 123456;
    AGENT_TEST_ASSERT(ds4_engine_open(&w.engine, &opt) == 0);
    if (!w.engine) return 1;
    AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 4096) == 0);

    char workfile[] = "/tmp/ds4-agent-real-tool-XXXXXX";
    const int wfd = mkstemp(workfile);
    AGENT_TEST_ASSERT(wfd >= 0);
    const char workdata[] = "alpha line\nbeta line\n";
    AGENT_TEST_ASSERT(write(wfd, workdata, sizeof(workdata) - 1) ==
                      (ssize_t)(sizeof(workdata) - 1));
    close(wfd);

    ds4_tokens t = {0};
    ds4_chat_begin(w.engine, &t);
    agent_append_system_prompt(w.engine, &t, NULL, false);
    char prompt[512];
    snprintf(prompt, sizeof(prompt),
             "You must call the read tool. Read %s and reply with its first line. "
             "Do not answer from memory.", workfile);
    ds4_chat_append_message(w.engine, &t, "user", prompt);
    ds4_chat_append_assistant_prefix(w.engine, &t, DS4_THINK_NONE);
    char err[256] = {0};
    AGENT_TEST_ASSERT(agent_worker_sync_tokens(&w, &t, false, err, sizeof(err)) == 0);

    uint64_t rng = 1;
    int gen1 = 0, gen2 = 0;
    for (int i = 0; i < 256; i++) {
        const int tok = ds4_session_sample(w.session, 0.0f, 1, 1.0f, 0.0f, &rng);
        if (tok < 0 || ds4_token_is_stop(w.engine, tok)) break;
        ds4_tokens_push(&t, tok);
        AGENT_TEST_ASSERT(ds4_session_eval(w.session, tok, err, sizeof(err)) == 0);
        gen1++;
    }
    if (agent_tool_syntax_assistant_turn_uses_eos(
            agent_tool_syntax_for_engine(w.engine)))
        ds4_tokens_push(&t, ds4_token_eos(w.engine));

    ds4_chat_append_message(w.engine, &t, "tool", "alpha line\nbeta line\n");
    ds4_chat_append_assistant_prefix(w.engine, &t, DS4_THINK_NONE);
    AGENT_TEST_ASSERT(agent_worker_sync_tokens(&w, &t, false, err, sizeof(err)) == 0);
    for (int i = 0; i < 128; i++) {
        const int tok = ds4_session_sample(w.session, 0.0f, 1, 1.0f, 0.0f, &rng);
        if (tok < 0 || ds4_token_is_stop(w.engine, tok)) break;
        ds4_tokens_push(&t, tok);
        AGENT_TEST_ASSERT(ds4_session_eval(w.session, tok, err, sizeof(err)) == 0);
        gen2++;
    }
    if (agent_tool_syntax_assistant_turn_uses_eos(
            agent_tool_syntax_for_engine(w.engine)))
        ds4_tokens_push(&t, ds4_token_eos(w.engine));

    ds4_tokens_copy(&w.transcript, &t);
    w.session_dirty = true;
    char sha[41];
    int saved = 0;
    AGENT_TEST_ASSERT(agent_worker_save_session_now(&w, sha, &saved, err, sizeof(err)));
    AGENT_TEST_ASSERT(saved == t.len);

    char *path = agent_kv_path_for_sha(dir, sha);
    FILE *fp = fopen(path, "rb");
    AGENT_TEST_ASSERT(fp != NULL);
    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    char *text = NULL, *title = NULL;
    AGENT_TEST_ASSERT(ds4_kvstore_read_header(fp, &hdr, &text_bytes));
    AGENT_TEST_ASSERT(agent_kv_read_text(fp, text_bytes, &text, err, sizeof(err)));
    AGENT_TEST_ASSERT(agent_kv_read_title_trailer(fp, &hdr, &title, err, sizeof(err)));
    ds4_tokens trailer = {0};
    AGENT_TEST_ASSERT(agent_kv_read_token_trailer(
            fp, &hdr, true, &trailer, ds4_engine_vocab_size(w.engine),
            (uint8_t)ds4_engine_model_id(w.engine), err, sizeof(err)) ==
        AGENT_KV_TRAILER_PRESENT);
    fclose(fp);

    ds4_tokens rebuilt = {0};
    ds4_tokenize_rendered_chat(w.engine, text, &rebuilt);
    const int same = t.len == rebuilt.len &&
        (t.len == 0 || !memcmp(t.v, rebuilt.v, sizeof(t.v[0]) * (size_t)t.len));
    const char *saved_text = text;
    const int has_tool = strstr(saved_text, "｜DSML｜") != NULL;
    fprintf(stderr,
            "real session gen1=%d gen2=%d tokens=%d trailer=%d rebuilt=%d equal=%d tool=%d\n",
            gen1, gen2, t.len, trailer.len, rebuilt.len, same, has_tool);
    AGENT_TEST_ASSERT(same);
    AGENT_TEST_ASSERT(has_tool);

    /* Legacy view: same text, no trailer, flag cleared, no payload. */
    char legacy_path[PATH_MAX];
    snprintf(legacy_path, sizeof(legacy_path), "%s.legacy", path);
    FILE *lf = fopen(legacy_path, "wb");
    AGENT_TEST_ASSERT(lf != NULL);
    uint8_t lh[DS4_KVSTORE_FIXED_HEADER];
    ds4_kvstore_fill_header(lh, hdr.model_id, hdr.quant_bits, hdr.reason,
                            hdr.ext_flags & ~DS4_KVSTORE_EXT_AGENT_TOKENS,
                            hdr.tokens, hdr.hits, hdr.ctx_size,
                            hdr.created_at, hdr.last_used, 0);
    uint8_t ltb[4];
    ds4_kvstore_le_put32(ltb, text_bytes);
    AGENT_TEST_ASSERT(fwrite(lh, 1, sizeof(lh), lf) == sizeof(lh));
    AGENT_TEST_ASSERT(fwrite(ltb, 1, sizeof(ltb), lf) == sizeof(ltb));
    AGENT_TEST_ASSERT(fwrite(text, 1, text_bytes, lf) == text_bytes);
    AGENT_TEST_ASSERT(agent_kv_write_title_trailer(lf, title, err, sizeof(err)));
    AGENT_TEST_ASSERT(fclose(lf) == 0);

    ds4_session_free(w.session);
    w.session = NULL;
    AGENT_TEST_ASSERT(ds4_session_create(&w.session, w.engine, 4096) == 0);
    ds4_tokens restored = {0};
    agent_kv_session_meta meta = {0};
    char lerr[256] = {0};
    const bool legacy_ok = agent_kv_load_path(&w, legacy_path, sha, NULL, 0,
                                              &restored, &meta, lerr,
                                              sizeof(lerr));
    fprintf(stderr, "real legacy load=%d restored=%d err=%s\n",
            legacy_ok, restored.len, lerr);
    AGENT_TEST_ASSERT(legacy_ok);
    AGENT_TEST_ASSERT(restored.len == t.len);
    agent_kv_session_meta_free(&meta);
    ds4_tokens_free(&restored);
    ds4_tokens_free(&rebuilt);
    ds4_tokens_free(&trailer);
    free(text);
    free(title);
    unlink(legacy_path);
    unlink(path);
    unlink(workfile);
    free(path);

    ds4_tokens_free(&t);
    ds4_tokens_free(&w.transcript);
    ds4_session_free(w.session);
    ds4_engine_close(w.engine);
    free(w.cache_dir);
    free(w.session_title);
    pthread_mutex_destroy(&w.mu);
    rmdir(dir);
    return agent_test_failures ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--real-session-rebuild")) return test_real_session_rebuild(argv[2]);
    if (argc == 3 && !strcmp(argv[1], "--full-context-save")) return test_full_context_save(argv[2]);
    if (argc == 3 && !strcmp(argv[1], "--think-fixture")) return test_v41_thinking(argv[2]);
    if (argc == 2 && !strcmp(argv[1], "--terminal-driver")) return test_terminal_driver();
    if (argc == 3 && !strcmp(argv[1], "--terminal-fixtures")) test_output_dir = argv[2];
    char *options[] = {"ds4-agent", "--model", "qwen.gguf",
                    "--vision", "mmproj.gguf", "--non-interactive", "-p", "test"};
    agent_config cfg = parse_options((int)(sizeof(options) / sizeof(options[0])), options);
    AGENT_TEST_ASSERT(cfg.engine.vision_path && !strcmp(cfg.engine.vision_path, "mmproj.gguf"));
    AGENT_TEST_ASSERT(cfg.engine.model_path && !strcmp(cfg.engine.model_path, "qwen.gguf"));
    AGENT_TEST_ASSERT(cfg.gen.n_predict == 1000000);
    char *limited[] = {"ds4-agent", "--ctx", "4096", "-n", "17"};
    AGENT_TEST_ASSERT(parse_options(5, limited).gen.n_predict == 17);
    char *long_reply[] = {"ds4-agent", "--ctx", "4096", "--tokens", "123456"};
    AGENT_TEST_ASSERT(parse_options(5, long_reply).gen.n_predict == 123456);
    ds4_agent_unit_tests_run();
    test_v41_tool_syntax();
    test_qwen_tool_syntax();
    test_compaction_thinking();
    test_compaction_boundaries();
    test_tool_headroom();
    test_observation_error_is_not_context_exhaustion();
    test_atomic_file_tools();
    test_streaming_file_tools();
    test_chatlog();
    test_shell_spawn();
    test_background_jobs();
    test_fragmented_terminal_input();
    test_shell_terminal_controls();
    test_compaction_output();
    test_markdown_literals();
    test_thinking_style();
    test_thinking_markdown();
    test_mistral_preview();
    test_hint_rendering();
    test_unicode_output_and_footer();
    test_footer_only_updates();
    test_tool_contracts();
    if (agent_test_failures) {
        fprintf(stderr, "ds4-agent tests: %d failure(s)\n",
                agent_test_failures);
        return 1;
    }
    puts("ds4-agent tests: ok");
    return 0;
}
