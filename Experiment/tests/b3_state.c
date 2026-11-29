/* M7.3 C1：neuro_b3_state 侧车 v2 的独立链接测试。
 * 只链接 runtime/neuro_b3_state.c + core/neuro_io.c（neuro_crc32）。 */
#include "neuro_b3_state.h"
#include "neuro_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            g_fails++;                                                      \
            printf("FAIL %s\n", msg);                                       \
        }                                                                   \
    } while (0)

static const char *k_path = "b3_state_t.bin";

static void fill_state(NeuroB3State *s, uint32_t stage) {
    memset(s, 0, sizeof(*s));
    s->stage = stage;
    s->n_pairs = NEURO_B3_STATE_N_PAIRS;
    s->n_units = NEURO_B3_STATE_N_UNITS;
    s->n_lab = NEURO_B3_STATE_N_LAB;
    s->t_steps = NEURO_B3_STATE_T_STEPS;
    for (int i = 0; i < 4; i++) {
        s->seed[i] = 0x0123456789abcdefull * (uint64_t)(i + 1);
        s->stream[i] = 0xfedcba9876543210ull - (uint64_t)(i * 7);
    }
    s->crc_weight = 0xd59de2aau;
    s->crc_slots = 0xa68fe8f3u;
    s->crc_decoder = 0x165b259du;
    s->container_bytes = 172167868ull;
    for (int i = 0; i < 8; i++) s->config_digest[i] = (uint8_t)(0x40 + i);
    s->before = 0.510000;
    s->ece_before = 0.127955;
    s->clean_before = 0.571856;
    s->mean_rate_top = 0.128629;
    s->active_units = 918.643;
    s->temp_before = 32.0f;
    s->writes_online = 734;
    s->writes_sleep = 611;
    s->writes_refresh = 0;
    for (int i = 0; i < 16; i++) s->writes_round[i] = (uint32_t)(493 / (i + 1));
}

static int same_state(const NeuroB3State *a, const NeuroB3State *b) {
    if (a->stage != b->stage || a->n_pairs != b->n_pairs ||
        a->n_units != b->n_units || a->n_lab != b->n_lab ||
        a->t_steps != b->t_steps)
        return 0;
    if (memcmp(a->seed, b->seed, sizeof(a->seed)) != 0) return 0;
    if (memcmp(a->stream, b->stream, sizeof(a->stream)) != 0) return 0;
    if (a->crc_weight != b->crc_weight || a->crc_slots != b->crc_slots ||
        a->crc_decoder != b->crc_decoder)
        return 0;
    if (a->container_bytes != b->container_bytes) return 0;
    if (memcmp(a->config_digest, b->config_digest, 8) != 0) return 0;
    if (a->before != b->before || a->ece_before != b->ece_before ||
        a->clean_before != b->clean_before || a->mean_rate_top != b->mean_rate_top ||
        a->active_units != b->active_units || a->temp_before != b->temp_before)
        return 0;
    if (a->writes_online != b->writes_online || a->writes_sleep != b->writes_sleep ||
        a->writes_refresh != b->writes_refresh)
        return 0;
    if (memcmp(a->writes_round, b->writes_round, sizeof(a->writes_round)) != 0)
        return 0;
    return 1;
}

static int save_bytes(const uint8_t *buf, size_t len) {
    FILE *f = fopen(k_path, "wb");
    if (!f) return 0;
    int ok = fwrite(buf, 1, len, f) == len;
    if (fclose(f) != 0) ok = 0;
    return ok;
}

static long file_size(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long n = ftell(f);
    fclose(f);
    return n;
}

int main(void) {
    remove(k_path);

    CHECK(neuro_b3_state_bytes() == 264, "state bytes = 264");
    CHECK(neuro_b3_state_abi_version() == NEURO_B3_STATE_ABI_VERSION,
          "state abi version");

    /* 编码 -> 落盘 -> 读取：全字段一致。 */
    NeuroB3State s;
    fill_state(&s, 2);
    uint8_t *buf = NULL;
    size_t len = 0;
    CHECK(neuro_b3_state_encode(&s, &buf, &len) == 0, "encode ok");
    CHECK(len == 264 && buf != NULL, "encode len = 264");
    CHECK(neuro_b3_state_write(k_path, buf, len) == 0, "write ok");
    CHECK(file_size(k_path) == 264, "file bytes = 264");
    CHECK(file_size("b3_state_t.bin.tmp") < 0, "no .tmp residue");

    NeuroB3State r;
    CHECK(neuro_b3_state_read(k_path, &r) == 0, "read ok");
    CHECK(same_state(&s, &r), "round-trip all fields");

    /* 覆盖写同一路径必须成功（原子替换）。 */
    CHECK(neuro_b3_state_write(k_path, buf, len) == 0, "overwrite ok");
    CHECK(neuro_b3_state_read(k_path, &r) == 0, "read after overwrite ok");

    /* 非 264 长度拒绝。 */
    CHECK(neuro_b3_state_write(k_path, buf, len - 1) == NEURO_E_BAD_ARG,
          "write rejects short buffer");

    /* 缺失文件。 */
    remove(k_path);
    CHECK(neuro_b3_state_read(k_path, &r) == NEURO_E_IO, "missing file -> IO");

    /* 以下负例都从合法字节出发，逐字节篡改。 */
    uint8_t bad[264];
    memcpy(bad, buf, 264);

    /* 截断。 */
    CHECK(save_bytes(bad, 100) && neuro_b3_state_read(k_path, &r) ==
              NEURO_E_STATE_CORRUPT, "truncated -> corrupt");
    /* 空文件。 */
    CHECK(save_bytes(bad, 0) && neuro_b3_state_read(k_path, &r) ==
              NEURO_E_STATE_CORRUPT, "empty -> corrupt");
    /* 超长。 */
    {
        uint8_t big[265];
        memcpy(big, bad, 264);
        big[264] = 0;
        CHECK(save_bytes(big, 265) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_STATE_CORRUPT, "oversized -> corrupt");
    }
    /* 单字节损坏（temp_before 区）。 */
    {
        uint8_t t[264];
        memcpy(t, bad, 264);
        t[179] ^= 0x01;
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_STATE_CORRUPT, "payload byte flip -> corrupt");
    }
    /* magic。 */
    {
        uint8_t t[264];
        memcpy(t, bad, 264);
        t[0] ^= 0xff;
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_STATE_CORRUPT, "bad magic -> corrupt");
    }
    /* version / header_size / abi：不支持。 */
    {
        uint8_t t[264];
        memcpy(t, bad, 264);
        t[8] = 3;
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_UNSUPPORTED, "version 3 -> unsupported");
        memcpy(t, bad, 264);
        t[12] = 1;
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_UNSUPPORTED, "header_size 1 -> unsupported");
        memcpy(t, bad, 264);
        t[16] = 2;
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_UNSUPPORTED, "abi 2 -> unsupported");
    }
    /* 维度 / 阶段 / reserved。 */
    {
        uint8_t t[264];
        memcpy(t, bad, 264);
        t[24] = 1;   /* n_pairs 低字节 */
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_STATE_CORRUPT, "n_pairs mismatch -> corrupt");
        memcpy(t, bad, 264);
        t[20] = 0;   /* stage = 0 */
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_STATE_CORRUPT, "stage 0 -> corrupt");
        memcpy(t, bad, 264);
        t[20] = 4;   /* stage = 4 */
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_STATE_CORRUPT, "stage 4 -> corrupt");
        memcpy(t, bad, 264);
        t[116] = 1;  /* reserved0 */
        CHECK(save_bytes(t, 264) && neuro_b3_state_read(k_path, &r) ==
                  NEURO_E_STATE_CORRUPT, "reserved0 != 0 -> corrupt");
    }
    /* stage=3（done）本身可读；是否可恢复由 neuro_b3 判定。 */
    {
        NeuroB3State d;
        fill_state(&d, 3);
        uint8_t *db = NULL;
        size_t dl = 0;
        CHECK(neuro_b3_state_encode(&d, &db, &dl) == 0, "encode done stage");
        CHECK(save_bytes(db, dl) && neuro_b3_state_read(k_path, &r) == 0,
              "done stage readable");
        free(db);
    }
    /* 编码参数防护。 */
    {
        NeuroB3State bad_state;
        uint8_t *nb = NULL;
        size_t nl = 0;
        fill_state(&bad_state, 1);
        bad_state.n_pairs = 1;
        CHECK(neuro_b3_state_encode(&bad_state, &nb, &nl) == NEURO_E_BAD_ARG,
              "encode rejects bad dims");
        fill_state(&bad_state, 0);
        CHECK(neuro_b3_state_encode(&bad_state, &nb, &nl) == NEURO_E_BAD_ARG,
              "encode rejects stage 0");
        fill_state(&bad_state, 4);
        CHECK(neuro_b3_state_encode(&bad_state, &nb, &nl) == NEURO_E_BAD_ARG,
              "encode rejects stage 4");
    }

    free(buf);
    remove(k_path);
    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
