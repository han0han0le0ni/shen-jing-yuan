/* M7.4 H7：neuro_health 独立链接单元测试（不依赖 B3）。 */
#include "neuro_health.h"
#include "neuro_io.h"

#include <stdio.h>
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

static const char *k_path = "neuro_health_t.jsonl";

static void fill(NeuroHealth *h) {
    memset(h, 0, sizeof(*h));
    h->cmd = "train";
    h->ok = 1;
    h->exit_code = 0;
    h->seed = 2001;
    h->stage = 3;
    h->n_pairs = 1002;
    h->before = 0.51;
    h->after = 0.96;
    h->ece_after = 0.022986041;
    h->temp_after = 256.0f;
    h->clean_after = 0.998003992;
    h->clean_inter = 1.0;
    h->noisy_inter = 0.965;
    h->writes = 1374;
    h->crc_weight = 0xd59de2aau;
    h->container_bytes = 172167868ull;
    h->wall_ms = 4094.0;
    h->rss_peak_mb = 253.1;
    h->ckpt = "ck.neuro";
    h->state = "ck.b3s";
    h->readonly = 0;
    h->play_acc = -1.0;
    h->note = "";
}

static int has(const char *s, const char *needle) { return strstr(s, needle) != NULL; }

int main(void) {
    remove(k_path);

    CHECK(neuro_health_abi_version() == NEURO_HEALTH_ABI_VERSION, "abi version");

    NeuroHealth h;
    fill(&h);
    char line[1024];
    CHECK(neuro_health_line(&h, 1, line, sizeof(line)) == 0, "encode ok");
    CHECK(has(line, "\"schema\":\"neuro.health.v1\""), "schema field");
    CHECK(has(line, "\"seq\":1"), "seq field");
    CHECK(has(line, "\"cmd\":\"train\""), "cmd field");
    CHECK(has(line, "\"ok\":true"), "ok true");
    CHECK(has(line, "\"exit\":0"), "exit field");
    CHECK(has(line, "\"seed\":2001"), "seed field");
    CHECK(has(line, "\"after\":0.960000000"), "after 9 decimals");
    CHECK(has(line, "\"temp_after\":256.0"), "temp 1 decimal");
    CHECK(has(line, "\"crc_w\":\"d59de2aa\""), "crc hex");
    CHECK(has(line, "\"container_bytes\":172167868"), "container bytes");
    CHECK(has(line, "\"ckpt\":\"ck.neuro\""), "ckpt");
    CHECK(has(line, "\"play_acc\":-1.000000000"), "play_acc negative");
    CHECK(line[strlen(line) - 1] == '}', "line ends with brace");
    CHECK(!has(line, "\n"), "no raw newline");

    /* 转义：引号、反斜杠、换行、控制字符。 */
    NeuroHealth e = h;
    e.note = "a\"b\\c\nd\x01";
    CHECK(neuro_health_line(&e, 2, line, sizeof(line)) == 0, "escape encode ok");
    CHECK(has(line, "a\\\"b\\\\c\\nd\\u0001"), "escape sequences");
    CHECK(!has(line, "\n"), "escape has no raw newline");

    /* NULL 字符串按空串输出。 */
    NeuroHealth n = h;
    n.ckpt = NULL;
    n.state = NULL;
    n.note = NULL;
    CHECK(neuro_health_line(&n, 3, line, sizeof(line)) == 0, "null strings ok");
    CHECK(has(line, "\"ckpt\":\"\""), "null ckpt empty");
    CHECK(has(line, "\"note\":\"\""), "null note empty");

    CHECK(neuro_health_line(&h, 1, line, 16) == NEURO_E_BAD_ARG, "small cap rejected");
    CHECK(neuro_health_line(NULL, 1, line, sizeof(line)) == NEURO_E_BAD_ARG,
          "null health rejected");

    /* 计数：缺失文件为 0；追加后递增。 */
    CHECK(neuro_health_count(k_path) == 0, "missing file count 0");
    uint32_t seq = 0;
    CHECK(neuro_health_append(k_path, &h, &seq) == 0 && seq == 1, "append seq 1");
    CHECK(neuro_health_append(k_path, &h, &seq) == 0 && seq == 2, "append seq 2");
    NeuroHealth p = h;
    p.cmd = "play";
    p.readonly = 1;
    p.play_acc = 0.998003992;
    CHECK(neuro_health_append(k_path, &p, &seq) == 0 && seq == 3, "append seq 3");
    CHECK(neuro_health_count(k_path) == 3, "count 3");

    /* 文件末尾必须是换行，且每行首字符为 '{'。 */
    {
        FILE *f = fopen(k_path, "rb");
        CHECK(f != NULL, "reopen ok");
        int lines = 0, bad = 0;
        char buf[1024];
        while (f && fgets(buf, sizeof(buf), f)) {
            lines++;
            if (buf[0] != '{') bad++;
        }
        if (f) fclose(f);
        CHECK(lines == 3, "file has 3 lines");
        CHECK(bad == 0, "each line starts with brace");
    }

    /* 不存在的目录 -> IO。 */
    CHECK(neuro_health_append("no_such_dir/x/health.jsonl", &h, NULL) == NEURO_E_IO,
          "missing dir -> IO");
    CHECK(neuro_health_append(NULL, &h, NULL) == NEURO_E_BAD_ARG, "null path");

    remove(k_path);
    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
