#include "neuro_ckpt_gen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neuro_io.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#  include <io.h>
#else
#  include <dirent.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

static void rot_fault(const char *point) {
    const char *v = getenv("NEURO_FAULT");
    if (v && strcmp(v, point) == 0) {
        fflush(NULL);
        _exit(137);
    }
}

static void gen_name(char *buf, size_t n, uint32_t tag) {
    snprintf(buf, n, "g%08u", tag);
}

static void path_join(char *out, size_t n, const char *dir, const char *name) {
#ifdef _WIN32
    snprintf(out, n, "%s\\%s", dir, name);
#else
    snprintf(out, n, "%s/%s", dir, name);
#endif
}

static int file_exists(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int copy_sync(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    if (!in) return 0;
    FILE *out = fopen(dst, "wb");
    if (!out) { fclose(in); return 0; }

    int ok = 1;
    unsigned char buf[1u << 16];
    for (;;) {
        size_t n = fread(buf, 1, sizeof(buf), in);
        if (n && fwrite(buf, 1, n, out) != n) { ok = 0; break; }
        if (n < sizeof(buf)) {
            if (ferror(in)) ok = 0;
            break;
        }
    }
    if (ok && fflush(out) != 0) ok = 0;
#ifdef _WIN32
    if (ok && _commit(_fileno(out)) != 0) ok = 0;
#else
    if (ok && fsync(fileno(out)) != 0) ok = 0;
#endif
    if (fclose(out) != 0) ok = 0;
    fclose(in);
    return ok;
}

static void remove_tree(const char *dir) {
    char c[1024], s[1024];
    path_join(c, sizeof(c), dir, "container.neuro");
    path_join(s, sizeof(s), dir, "state.b3s");
    remove(c);
    remove(s);
#ifdef _WIN32
    RemoveDirectoryA(dir);
#else
    rmdir(dir);
#endif
}

static int list_gens(const char *root, uint32_t *tags, int max) {
    int n = 0;
#ifdef _WIN32
    char pat[1024];
    path_join(pat, sizeof(pat), root, "g*");
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        const char *nm = fd.cFileName;
        if (strlen(nm) != 9 || nm[0] != 'g') continue;
        int digits = 1;
        for (int i = 1; i < 9; i++)
            if (nm[i] < '0' || nm[i] > '9') { digits = 0; break; }
        if (!digits) continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (n < max) tags[n] = (uint32_t)strtoul(nm + 1, NULL, 10);
            n++;
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(root);
    if (!d) return 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        const char *nm = e->d_name;
        if (strlen(nm) != 9 || nm[0] != 'g') continue;
        int digits = 1;
        for (int i = 1; i < 9; i++)
            if (nm[i] < '0' || nm[i] > '9') { digits = 0; break; }
        if (!digits) continue;
        if (n < max) tags[n] = (uint32_t)strtoul(nm + 1, NULL, 10);
        n++;
    }
    closedir(d);
#endif
    int m = n < max ? n : max;
    for (int i = 0; i < m; i++)
        for (int j = i + 1; j < m; j++)
            if (tags[j] < tags[i]) {
                uint32_t t = tags[i]; tags[i] = tags[j]; tags[j] = t;
            }
    return m;
}

int neuro_ckpt_prune(const char *root, int keep) {
    if (!root) return NEURO_E_BAD_ARG;
    if (keep < 1) keep = 1;
    if (keep > 8) keep = 8;

    uint32_t tags[NEURO_CKPT_NAMES];
    int n = list_gens(root, tags, NEURO_CKPT_NAMES);
    for (int i = 0; i < n - keep; i++) {
        char nm[32], dir[1024];
        gen_name(nm, sizeof(nm), tags[i]);
        path_join(dir, sizeof(dir), root, nm);
        remove_tree(dir);
    }
    return NEURO_OK;
}

int neuro_ckpt_commit(const char *root, uint32_t tag,
                      const char *src_container, const char *src_state,
                      int keep, char *out_dir, size_t out_len) {
    if (!root || !src_container || !src_state) return NEURO_E_BAD_ARG;
    if (keep < 1) keep = 1;
    if (keep > 8) keep = 8;

#ifdef _WIN32
    CreateDirectoryA(root, NULL);
#else
    mkdir(root, 0777);
#endif

    char nm[32], tmp[1024], fin[1024];
    gen_name(nm, sizeof(nm), tag);
    path_join(tmp, sizeof(tmp), root, nm);
    size_t tl = strlen(tmp);
    snprintf(tmp + tl, sizeof(tmp) - tl, ".tmp");
    path_join(fin, sizeof(fin), root, nm);

    remove_tree(tmp);
#ifdef _WIN32
    if (!CreateDirectoryA(tmp, NULL)) return NEURO_E_IO;
#else
    if (mkdir(tmp, 0777) != 0) return NEURO_E_IO;
#endif

    char dc[1024], ds[1024];
    path_join(dc, sizeof(dc), tmp, "container.neuro");
    path_join(ds, sizeof(ds), tmp, "state.b3s");
    if (!copy_sync(src_container, dc) || !copy_sync(src_state, ds)) {
        remove_tree(tmp);
        return NEURO_E_IO;
    }

#ifdef _WIN32
    if (!MoveFileExA(tmp, fin, 0)) { remove_tree(tmp); return NEURO_E_CHECKPOINT; }
#else
    if (rename(tmp, fin) != 0) { remove_tree(tmp); return NEURO_E_CHECKPOINT; }
#endif
    rot_fault("rot_after_dir_rename");

    neuro_ckpt_prune(root, keep);
    if (out_dir && out_len) snprintf(out_dir, out_len, "%s", fin);
    return NEURO_OK;
}

int neuro_ckpt_latest(const char *root, NeuroPairCheck check, void *ctx,
                      char *container_out, size_t c_len,
                      char *state_out, size_t s_len,
                      uint32_t *tag_out) {
    if (!root) return NEURO_E_BAD_ARG;
    uint32_t tags[NEURO_CKPT_NAMES];
    int n = list_gens(root, tags, NEURO_CKPT_NAMES);
    for (int i = n - 1; i >= 0; i--) {
        char nm[32], dir[1024], dc[1024], ds[1024];
        gen_name(nm, sizeof(nm), tags[i]);
        path_join(dir, sizeof(dir), root, nm);
        path_join(dc, sizeof(dc), dir, "container.neuro");
        path_join(ds, sizeof(ds), dir, "state.b3s");
        if (!file_exists(dc) || !file_exists(ds)) continue;
        if (check && check(dc, ds, ctx) != NEURO_OK) continue;
        if (container_out && c_len) snprintf(container_out, c_len, "%s", dc);
        if (state_out && s_len) snprintf(state_out, s_len, "%s", ds);
        if (tag_out) *tag_out = tags[i];
        return NEURO_OK;
    }
    return NEURO_E_STATE_MISMATCH;
}
