/* M9.1 崩溃注入验收：容器/侧车两次 rename 之间的强杀与错配拒绝。
 *
 * 用法：
 *   m9_1 <workdir>                     父进程：建基线，跑 F1-F4/D6/D7
 *   m9_1 child <path> <ckpt> <state> <seed>
 *                                      子进程：build + train 到 ONLINE 并写检查点
 *
 * 故障注入由环境变量 NEURO_FAULT 控制，点位于 neuro_io.c / neuro_b3_state.c。
 * 预注册：audit/m9_1_prereg_2026-11-29.md（D2-D7）。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "container_neuro.h"
#include "neuro_io.h"
#include "neuro_b3.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#  include <process.h>
#endif

#define CHUNK (1u << 20)

static int g_checks = 0;
static int g_fail = 0;

static void check(int cond, const char *tag, const char *detail) {
    g_checks++;
    if (cond) {
        printf("M9.1 %-28s PASS%s%s\n", tag, detail && *detail ? "  " : "", detail ? detail : "");
    } else {
        g_fail++;
        printf("M9.1 %-28s FAIL  %s\n", tag, detail ? detail : "");
    }
}

static int file_size(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long n = ftell(f);
    fclose(f);
    return (int)n;
}

static int files_equal(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb");
    FILE *fb = fopen(b, "rb");
    if (!fa || !fb) { if (fa) fclose(fa); if (fb) fclose(fb); return 0; }
    unsigned char *ba = (unsigned char *)malloc(CHUNK);
    unsigned char *bb = (unsigned char *)malloc(CHUNK);
    int eq = 1;
    if (!ba || !bb) eq = 0;
    while (eq) {
        size_t na = fread(ba, 1, CHUNK, fa);
        size_t nb = fread(bb, 1, CHUNK, fb);
        if (na != nb) { eq = 0; break; }
        if (na == 0) break;
        if (memcmp(ba, bb, na) != 0) { eq = 0; break; }
    }
    if (eq && (ferror(fa) || ferror(fb))) eq = 0;
    free(ba); free(bb);
    fclose(fa); fclose(fb);
    return eq;
}

static int copy_file(const char *src, const char *dst) {
    return CopyFileA(src, dst, FALSE) ? 1 : 0;
}

static int exists(const char *p) { return GetFileAttributesA(p) != INVALID_FILE_ATTRIBUTES; }

static int spawn_child(const char *self, const char *path, const char *ckpt,
                       const char *state, uint64_t seed) {
    char seedbuf[32];
    snprintf(seedbuf, sizeof(seedbuf), "%llu", (unsigned long long)seed);
    intptr_t rc = _spawnl(_P_WAIT, self, self, "child", path, ckpt, state, seedbuf,
                          (char *)NULL);
    return (int)rc;
}

static int run_child(const char *self, const char *fault, const char *path,
                     const char *ckpt, const char *state, uint64_t seed) {
    if (fault) SetEnvironmentVariableA("NEURO_FAULT", fault);
    else SetEnvironmentVariableA("NEURO_FAULT", NULL);
    int rc = spawn_child(self, path, ckpt, state, seed);
    SetEnvironmentVariableA("NEURO_FAULT", NULL);
    return rc;
}

static int child_main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: m9_1 child <path> <ckpt> <state> <seed>\n");
        return 2;
    }
    const char *path = argv[2];
    const char *ckpt = argv[3];
    const char *state = argv[4];
    uint64_t seed = (uint64_t)strtoull(argv[5], NULL, 10);

    int rc = neuro_b3_build_container(path, seed);
    if (rc != NEURO_OK) {
        fprintf(stderr, "build failed: %d %s\n", rc, neuro_io_strerror(rc));
        return 1;
    }
    NeuroB3Metrics m;
    rc = neuro_b3_run_ckpt(path, ckpt, state, NULL, 1u, &m);
    if (rc != NEURO_OK) {
        fprintf(stderr, "run_ckpt failed: %d %s\n", rc, neuro_io_strerror(rc));
        return 1;
    }
    return 0;
}

static void path_join(char *out, size_t n, const char *dir, const char *name) {
    snprintf(out, n, "%s\\%s", dir, name);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "child") == 0) return child_main(argc, argv);
    if (argc < 2) {
        fprintf(stderr, "usage: m9_1 <workdir>\n");
        return 2;
    }

    const char *dir = argv[1];
    _mkdir(dir);

    char self[MAX_PATH];
    if (!GetModuleFileNameA(NULL, self, MAX_PATH)) {
        fprintf(stderr, "GetModuleFileName failed\n");
        return 2;
    }

    char oldPath[MAX_PATH], oldCk[MAX_PATH], oldSt[MAX_PATH];
    char refPath[MAX_PATH], refCk[MAX_PATH], refSt[MAX_PATH];
    path_join(oldPath, sizeof(oldPath), dir, "old.neuro");
    path_join(oldCk, sizeof(oldCk), dir, "old_ck.neuro");
    path_join(oldSt, sizeof(oldSt), dir, "old_ck.b3s");
    path_join(refPath, sizeof(refPath), dir, "ref.neuro");
    path_join(refCk, sizeof(refCk), dir, "ref_ck.neuro");
    path_join(refSt, sizeof(refSt), dir, "ref_ck.b3s");

    /* 基线：旧对 2001，新参考对 2002。 */
    int rcOld = run_child(self, NULL, oldPath, oldCk, oldSt, 2001u);
    int rcRef = run_child(self, NULL, refPath, refCk, refSt, 2002u);
    check(rcOld == 0 && rcRef == 0, "setup", "baseline pairs");
    check(file_size(oldSt) == 264 && file_size(refSt) == 264, "setup-sidecar",
          "sidecar 264 B");

    /* 参考的 DONE 容器：用于 F4 / D6 的最终态比较。 */
    char refwCk[MAX_PATH], refwSt[MAX_PATH];
    path_join(refwCk, sizeof(refwCk), dir, "refw_ck.neuro");
    path_join(refwSt, sizeof(refwSt), dir, "refw_st.b3s");
    copy_file(refCk, refwCk);
    copy_file(refSt, refwSt);
    NeuroB3Metrics mref;
    int rcRefDone = neuro_b3_resume_state(refwCk, refwSt, NULL, &mref);
    check(rcRefDone == NEURO_OK, "setup-resume-ref", neuro_io_strerror(rcRefDone));

    /* ---------------- F1: 容器 temp 已 fsync，rename 前 ---------------- */
    {
        char p[MAX_PATH], ck[MAX_PATH], st[MAX_PATH], tmp[MAX_PATH + 8];
        path_join(p, sizeof(p), dir, "f1.neuro");
        path_join(ck, sizeof(ck), dir, "f1_ck.neuro");
        path_join(st, sizeof(st), dir, "f1_st.b3s");
        snprintf(tmp, sizeof(tmp), "%s.tmp", ck);
        copy_file(oldCk, ck);
        copy_file(oldSt, st);

        int rc = run_child(self, "ckpt_after_temp", p, ck, st, 2002u);
        check(rc == 137, "D2-exit", "expect 137");
        check(files_equal(ck, oldCk) && files_equal(st, oldSt), "D2-main-untouched",
              "old pair intact");
        check(exists(tmp) && files_equal(tmp, refCk), "D2-temp", "complete tmp, ignored");
        check(!exists(tmp) || file_size(tmp) == file_size(refCk), "D2-temp-size", "");

        char wc[MAX_PATH], ws[MAX_PATH];
        path_join(wc, sizeof(wc), dir, "f1w_ck.neuro");
        path_join(ws, sizeof(ws), dir, "f1w_st.b3s");
        copy_file(ck, wc);
        copy_file(st, ws);
        NeuroB3Metrics m;
        int rr = neuro_b3_resume_state(wc, ws, NULL, &m);
        check(rr == NEURO_OK, "D2-resume-old", neuro_io_strerror(rr));
    }

    /* ---------------- F2: 容器 rename 后，侧车写入前 ---------------- */
    char f2Ck[MAX_PATH], f2St[MAX_PATH];
    {
        char p[MAX_PATH];
        path_join(p, sizeof(p), dir, "f2.neuro");
        path_join(f2Ck, sizeof(f2Ck), dir, "f2_ck.neuro");
        path_join(f2St, sizeof(f2St), dir, "f2_st.b3s");
        copy_file(oldCk, f2Ck);
        copy_file(oldSt, f2St);

        int rc = run_child(self, "ckpt_after_rename", p, f2Ck, f2St, 2002u);
        check(rc == 137, "D3-exit", "expect 137");
        check(files_equal(f2Ck, refCk) && files_equal(f2St, oldSt),
              "D3-mixed-pair", "new container + old sidecar");

        NeuroB3Metrics m;
        int rr = neuro_b3_resume_state(f2Ck, f2St, NULL, &m);
        check(rr == NEURO_E_STATE_MISMATCH, "D3-reject", neuro_io_strerror(rr));
        check(files_equal(f2Ck, refCk) && files_equal(f2St, oldSt),
              "D3-no-modify", "working pair unchanged");
    }

    /* ---------------- F3: 侧车 temp 已 fsync，rename 前 ---------------- */
    {
        char p[MAX_PATH], ck[MAX_PATH], st[MAX_PATH], tmp[MAX_PATH + 8];
        path_join(p, sizeof(p), dir, "f3.neuro");
        path_join(ck, sizeof(ck), dir, "f3_ck.neuro");
        path_join(st, sizeof(st), dir, "f3_st.b3s");
        snprintf(tmp, sizeof(tmp), "%s.tmp", st);
        copy_file(oldCk, ck);
        copy_file(oldSt, st);

        int rc = run_child(self, "state_after_temp", p, ck, st, 2002u);
        check(rc == 137, "D4-exit", "expect 137");
        check(files_equal(ck, refCk) && files_equal(st, oldSt), "D4-mixed-pair",
              "new container + old sidecar");
        check(exists(tmp) && file_size(tmp) == 264, "D4-temp", "264 B state tmp");
        NeuroB3Metrics m;
        int rr = neuro_b3_resume_state(ck, st, NULL, &m);
        check(rr == NEURO_E_STATE_MISMATCH, "D4-reject", neuro_io_strerror(rr));
        check(files_equal(ck, refCk) && files_equal(st, oldSt), "D4-no-modify",
              "working pair unchanged");
    }

    /* ---------------- F4: 侧车 rename 后 ---------------- */
    {
        char p[MAX_PATH], ck[MAX_PATH], st[MAX_PATH];
        path_join(p, sizeof(p), dir, "f4.neuro");
        path_join(ck, sizeof(ck), dir, "f4_ck.neuro");
        path_join(st, sizeof(st), dir, "f4_st.b3s");
        copy_file(oldCk, ck);
        copy_file(oldSt, st);

        int rc = run_child(self, "state_after_rename", p, ck, st, 2002u);
        check(rc == 137, "D5-exit", "expect 137");
        check(files_equal(ck, refCk) && files_equal(st, refSt), "D5-new-pair",
              "both files new");

        NeuroB3Metrics m;
        int rr = neuro_b3_resume_state(ck, st, NULL, &m);
        check(rr == NEURO_OK, "D5-resume", neuro_io_strerror(rr));
        check(files_equal(ck, refwCk), "D5-final-equal", "final container == reference");
    }

    /* ---------------- D6: 从 F2 错配现场按流程恢复 ---------------- */
    {
        copy_file(oldCk, f2Ck);
        copy_file(oldSt, f2St);
        char wc[MAX_PATH], ws[MAX_PATH];
        path_join(wc, sizeof(wc), dir, "oldw_ck.neuro");
        path_join(ws, sizeof(ws), dir, "oldw_st.b3s");
        copy_file(oldCk, wc);
        copy_file(oldSt, ws);
        NeuroB3Metrics m1, m2;
        int r1 = neuro_b3_resume_state(f2Ck, f2St, NULL, &m1);
        int r2 = neuro_b3_resume_state(wc, ws, NULL, &m2);
        check(r1 == NEURO_OK && r2 == NEURO_OK, "D6-restore-resume",
              neuro_io_strerror(r1 < 0 ? r1 : r2));
        check(files_equal(f2Ck, wc), "D6-final-equal", "restored pair == clean run");
    }

    /* ---------------- D7: 未知故障值等同于未设 ---------------- */
    {
        char p[MAX_PATH], ck[MAX_PATH], st[MAX_PATH];
        path_join(p, sizeof(p), dir, "d7.neuro");
        path_join(ck, sizeof(ck), dir, "d7_ck.neuro");
        path_join(st, sizeof(st), dir, "d7_st.b3s");
        copy_file(oldCk, ck);
        copy_file(oldSt, st);
        int rc = run_child(self, "no_such_point", p, ck, st, 2002u);
        check(rc == 0, "D7-exit", "unknown value ignored");
        check(files_equal(ck, refCk) && files_equal(st, refSt), "D7-pair",
              "pair == reference");
    }

    printf("CHECKS %d FAIL %d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
