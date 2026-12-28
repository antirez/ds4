
#include <errno.h>
#include <libproc.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

enum { LONG = PATH_MAX * 2 };
static char at[LONG], up[LONG], to[LONG], bin[LONG], tmp[LONG], mine[1 << 16], other[1 << 16];

static bool from_the_command(void) {
    const pid_t top = getpgrp();
    size_t na = sizeof mine;
    int m[3] = {CTL_KERN, KERN_PROCARGS2, top};
    if (top == getpid() || sysctl(m, 3, mine, &na, NULL, 0)) return true;
    struct proc_bsdinfo i;
    for (pid_t p = getppid(); p > 1 && p != top; p = (pid_t)i.pbi_ppid) {
        if (proc_pidinfo(p, PROC_PIDTBSDINFO, 0, &i, sizeof i) <= 0) return true;
        if (!strcmp(i.pbi_comm, "xargs") || !strcmp(i.pbi_comm, "find")) continue;
        m[2] = p;
        size_t nb = sizeof other;
        if (sysctl(m, 3, other, &nb, NULL, 0) || nb != na || memcmp(mine, other, na)) return false;
    }
    return true;
}

static bool temporary(const char *path) {
    const char *t = getenv("TMPDIR");
    if (!strncmp(path, "/private/tmp/", 13) || !strncmp(path, "/private/var/folders/", 21)) return true;
    if (!t || !realpath(t, tmp)) return false;
    const size_t n = strlen(tmp);
    return n > 1 && !strncmp(path, tmp, n) && path[n] == '/';
}

static int put_away(const char *p, const struct stat *s) {
    const char *name = strrchr(p, '/');
    snprintf(up, sizeof up, "%.*s", name ? name == p ? 1 : (int)(name - p) : 1, name ? p : ".");
    name = name ? name + 1 : p;
    if (!realpath(up, at)) return -1;
    size_t n = strlen(at);
    snprintf(at + n, sizeof at - n, "%s%s", at[n - 1] == '/' ? "" : "/", name);
    if (temporary(at)) return 1;
    const char *home = getenv("HOME");
    struct stat d;
    struct statfs f;
    snprintf(bin, sizeof bin, "%s/.Trash", home ? home : "");
    if (!home || (mkdir(bin, 0700) && errno != EEXIST) || lstat(bin, &d)) return -1;
    if (d.st_dev != s->st_dev) {
        if (statfs(up, &f)) return -1;
        snprintf(bin, sizeof bin, "%s/.Trashes", f.f_mntonname);
        mkdir(bin, 01333);
        n = strlen(bin);
        snprintf(bin + n, sizeof bin - n, "/%u", (unsigned)getuid());
        if (mkdir(bin, 0700) && errno != EEXIST) return -1;
    }
    snprintf(to, sizeof to, "%s/%s", bin, name);
    for (int k = 2; !lstat(to, &d); k++) snprintf(to, sizeof to, "%s/%s %d", bin, name, k);
    return rename(p, to) ? -1 : 0;
}

int main(int argc, char **argv) {
    if (!from_the_command()) {
        argv[0] = "/bin/rm";
        execv(argv[0], argv);
        return 127;
    }
    bool force = false, deep = false, empty = false, tell = false;
    int k = 1, rc = 0;
    for (; k < argc && argv[k][0] == '-' && argv[k][1]; k++) {
        if (!strcmp(argv[k], "--")) { k++; break; }
        for (const char *o = argv[k] + 1; *o; o++) {
            if (!strchr("dfiIPRrvWx", *o)) { fprintf(stderr, "rm: illegal option -- %c\nusage: rm [-f | -i] [-dIPRrvWx] file ...\n", *o); return 64; }
            force |= *o == 'f'; deep |= *o == 'r' || *o == 'R'; empty |= *o == 'd'; tell |= *o == 'v';
        }
    }
    if (k == argc) { if (force) return 0; fprintf(stderr, "usage: rm [-f | -i] [-dIPRrvWx] file ...\n"); return 64; }
    for (; k < argc; k++) {
        char *p = argv[k];
        struct stat s;
        size_t n = strlen(p);
        while (n > 1 && p[n - 1] == '/') p[--n] = 0;
        const char *name = strrchr(p, '/');
        name = name && name[1] ? name + 1 : p;
        if (!strcmp(name, ".") || !strcmp(name, "..") || !strcmp(p, "/")) { fprintf(stderr, "rm: \"/\", \".\" and \"..\" may not be removed\n"); rc = 1; continue; }
        if (lstat(p, &s)) { if (!force || errno != ENOENT) { fprintf(stderr, "rm: %s: %s\n", p, strerror(errno)); rc = 1; } continue; }
        if (S_ISDIR(s.st_mode) && !deep) {
            if (!empty) { fprintf(stderr, "rm: %s: is a directory\n", p); rc = 1; continue; }
            if (rmdir(p)) { fprintf(stderr, "rm: %s: %s\n", p, strerror(errno)); rc = 1; }
            continue;
        }
        const int got = put_away(p, &s);
        if (got < 0) { fprintf(stderr, "rm: %s: cannot be moved to the Trash (%s); it was not deleted\n", p, strerror(errno)); rc = 1; }
        else if (got > 0) {
            char *real[] = {"/bin/rm", "-rf", "--", p, NULL};
            const pid_t c = fork();
            int w = 0;
            if (!c) { execv(real[0], real); _exit(127); }
            if (c < 0 || waitpid(c, &w, 0) < 0 || !WIFEXITED(w) || WEXITSTATUS(w)) rc = 1;
        }
        if (tell && got >= 0) printf("%s\n", p);
    }
    return rc;
}
