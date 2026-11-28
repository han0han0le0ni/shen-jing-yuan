/* M0 acceptance test: seed bundle, id codec, hot layout, container header,
 * er_eligible isolation, PDc row size. No external dependency beyond libm.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>

#include "neuro_types.h"
#include "seed_bundle.h"
#include "container_neuro.h"
#include "decode_pdc.h"

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

static void test_seed(void) {
    NeuroSeedBundle a, b, c;
    neuro_seed_bundle_init(&a, 12345u);
    neuro_seed_bundle_init(&b, 12345u);
    neuro_seed_bundle_init(&c, 12346u);

    CHECK(a.structure == b.structure);
    CHECK(a.weight == b.weight);
    CHECK(a.noise == b.noise);
    CHECK(a.trial_order == b.trial_order);
    CHECK(c.structure != a.structure);

    /* the four streams must be distinct */
    CHECK(a.structure != a.weight);
    CHECK(a.weight != a.noise);
    CHECK(a.noise != a.trial_order);

    /* streams advance independently */
    NeuroSeedBundle x = a, y = a;
    for (int i = 0; i < 1000; i++) (void)neuro_splitmix64(&x.noise);
    CHECK(x.noise != y.noise);
    CHECK(x.structure == y.structure);

    /* uniform sanity: mean 0.5, var 1/12 */
    NeuroSeedBundle u;
    neuro_seed_bundle_init(&u, 7u);
    double sum = 0.0, sum2 = 0.0;
    const int N = 20000;
    for (int i = 0; i < N; i++) {
        double v = neuro_rng_uniform01(&u.weight);
        sum += v;
        sum2 += v * v;
    }
    double mean = sum / N;
    double var = sum2 / N - mean * mean;
    CHECK(fabs(mean - 0.5) < 0.01);
    CHECK(fabs(var - (1.0 / 12.0)) < 0.005);

    /* selector */
    CHECK(neuro_seed_stream_ptr(&u, NEURO_STREAM_STRUCTURE) == &u.structure);
    CHECK(neuro_seed_stream_ptr(&u, NEURO_STREAM_TRIAL_ORDER) == &u.trial_order);
    CHECK(neuro_seed_stream_ptr(&u, NEURO_STREAM_COUNT) == NULL);
}

static void test_id(void) {
    NeuroIdParts p;
    char buf[32];
    NeuroIdParts q;
    NeuronKey key;

    memset(&p, 0, sizeof(p));
    strcpy(p.type, "SVI");
    p.batch = 12345u;
    p.parent = 678u;
    p.indiv = 0xDEADBEEFu;

    CHECK(neuro_id_format(&p, buf, sizeof(buf)) == NEURO_OK);
    CHECK(strlen(buf) == 20);   /* 3 + 1 + 4 + 1 + 4 + 1 + 6 */

    memset(&q, 0, sizeof(q));
    CHECK(neuro_id_parse(buf, &q) == NEURO_OK);
    CHECK(strcmp(q.type, "SVI") == 0);
    CHECK(q.batch == p.batch);
    CHECK(q.parent == p.parent);
    CHECK(q.indiv == p.indiv);

    CHECK(neuro_neuron_key_make(&p, &key) == NEURO_OK);
    CHECK(key.type_code == neuro_type_code("SVI"));
    CHECK(key.id_hash == neuro_fnv1a64(buf));
    CHECK(key.batch == p.batch && key.parent == p.parent && key.indiv == p.indiv);

    /* 2-char type -> 19 chars, 4-char type -> 21 chars */
    p.type[0] = 'G'; p.type[1] = 'R'; p.type[2] = '\0';
    CHECK(neuro_id_format(&p, buf, sizeof(buf)) == NEURO_OK);
    CHECK(strlen(buf) == 19);
    CHECK(neuro_id_parse(buf, &q) == NEURO_OK && strcmp(q.type, "GR") == 0);

    strcpy(p.type, "SVIL");
    CHECK(neuro_id_format(&p, buf, sizeof(buf)) == NEURO_OK);
    CHECK(strlen(buf) == 21);

    /* hash properties: stable and case sensitive */
    CHECK(neuro_fnv1a64("SVI-0001-0002-000003") ==
          neuro_fnv1a64("SVI-0001-0002-000003"));
    CHECK(neuro_fnv1a64("SVI") != neuro_fnv1a64("svi"));

    /* reject malformed ids */
    CHECK(neuro_id_parse("SVI-0001-0002", &q) != NEURO_OK);
    CHECK(neuro_id_parse("S-0001-0002-000003", &q) != NEURO_OK);
    CHECK(neuro_id_parse("SVILX-0001-0002-000003", &q) != NEURO_OK);
    CHECK(neuro_id_parse("SVI-00!1-0002-000003", &q) != NEURO_OK);
    CHECK(neuro_id_parse("SVI-0001-0002-00000", &q) != NEURO_OK);
    CHECK(neuro_id_parse("SVI-0001-0002-000003-EXTRA", &q) != NEURO_OK);

    /* capacity guard */
    char tiny[8];
    CHECK(neuro_id_format(&p, tiny, sizeof(tiny)) == NEURO_E_BAD_ARG);
}

static void test_layout(void) {
    CHECK(sizeof(NeuronKey) == 24);
    CHECK(sizeof(SynapseHot) == 32);
    CHECK(sizeof(PdcClass) == 16);
    CHECK(sizeof(NeuroHeader) == NEURO_HEADER_SIZE);
    CHECK(sizeof(NeuroBlockEntry) == NEURO_BLOCK_ENTRY_SIZE);

    CHECK(offsetof(SynapseHot, w) == 8);
    CHECK(offsetof(SynapseHot, e) == 12);
    CHECK(offsetof(SynapseHot, p_half) == 24);
    CHECK(offsetof(SynapseHot, flags) == 26);
    CHECK(offsetof(SynapseHot, last_tick) == 28);

    CHECK(neuro_synapse_block_bytes(1000000ull) == 32000000ull);
    CHECK(neuro_host_is_little_endian() == 1);
}

static void test_container(void) {
    static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
        { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };
    NeuroHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, k_magic, NEURO_MAGIC_SIZE);
    h.bom = NEURO_BOM_LE;
    h.float_format = NEURO_FLOAT_IEEE754;
    h.format_version = NEURO_FORMAT_VERSION;
    h.min_runner_version = NEURO_MIN_RUNNER_VERSION;
    h.header_size = (uint16_t)sizeof(NeuroHeader);
    h.block_count = 3;
    h.index_offset = sizeof(NeuroHeader);
    neuro_seed_bundle_init(&h.seed, 42u);

    CHECK(neuro_header_validate(&h) == NEURO_OK);
    CHECK(neuro_header_check_runner(&h, 1) == NEURO_OK);
    CHECK(neuro_header_check_runner(&h, 0) == NEURO_E_RUNNER_TOO_OLD);

    h.format_version = 99;
    CHECK(neuro_header_check_runner(&h, 1) == NEURO_E_FORMAT_TOO_NEW);
    h.format_version = NEURO_FORMAT_VERSION;

    /* probe only needs the first 10 bytes */
    uint8_t raw[10];
    memcpy(raw, k_magic, 8);
    raw[8] = NEURO_BOM_LE;
    raw[9] = NEURO_FLOAT_IEEE754;
    CHECK(neuro_magic_probe(raw) == NEURO_OK);
    raw[9] = 0x02;
    CHECK(neuro_magic_probe(raw) == NEURO_E_BAD_FLOAT);
    raw[8] = 0x02;
    CHECK(neuro_magic_probe(raw) == NEURO_E_BAD_BOM);

    h.bom = 0x02;
    CHECK(neuro_header_validate(&h) == NEURO_E_BAD_BOM);
    h.bom = NEURO_BOM_LE;

    h.header_size = 64;
    CHECK(neuro_header_validate(&h) == NEURO_E_BAD_HEADER);
    h.header_size = (uint16_t)sizeof(NeuroHeader);

    h.block_count = NEURO_BLOCK_COUNT;
    CHECK(neuro_header_validate(&h) == NEURO_E_BAD_HEADER);
    h.block_count = 3;

    h.index_offset = 8;
    CHECK(neuro_header_validate(&h) == NEURO_E_BAD_HEADER);
}

static void test_er_isolation(void) {
    /* Only er_eligible and not frozen synapses may receive error updates. */
    CHECK(neuro_apply_er(1.0f, 0.1f, 0) == 1.0f);
    CHECK(fabsf(neuro_apply_er(1.0f, 0.1f, NEURO_SYN_ER_ELIGIBLE) - 1.1f) < 1e-6f);
    CHECK(neuro_apply_er(1.0f, 0.1f, NEURO_SYN_ER_ELIGIBLE | NEURO_SYN_FROZEN) == 1.0f);
    CHECK(neuro_apply_er(1.0f, 0.1f, NEURO_SYN_INHIBITORY) == 1.0f);
    CHECK(neuro_er_allowed(NEURO_SYN_ER_ELIGIBLE) == 1);
    CHECK(neuro_er_allowed(0) == 0);

    /* rollback: traces decay, never silently keep old credit */
    float e[3] = { 1.0f, 1.0f, 1.0f };
    neuro_trace_after_rollback(e, 0.5f, 10);
    CHECK(fabsf(e[0] - 0.0009765625f) < 1e-9f);
    neuro_trace_after_rollback(e, 0.0f, 1);
    CHECK(e[0] == 0.0f && e[1] == 0.0f && e[2] == 0.0f);
}

/* ---------------------------------------------------------------- id stress
 * 100k ids: no duplicate string, no hash collision left unresolved, and
 * format(parse(id)) == id for every generated id. A duplicate is forced once
 * to exercise the INDIV retry path from spec/id_rules.md §3.
 */
#define ID_STRESS_N     100000
#define ID_TABLE_BITS   18
#define ID_TABLE_SIZE   (1u << ID_TABLE_BITS)

typedef struct {
    uint64_t hash;
    uint32_t off;
    uint8_t  used;
} IdSlot;

typedef struct {
    IdSlot *tab;
    char   *pool;
    size_t  pool_cap;
    size_t  pool_len;
    int     bucket_probes;        /* occupied bucket -> linear probe */
    int     hash_value_collisions;/* same 64-bit FNV hash, different string */
} IdPool;

/* 1 = inserted, 0 = duplicate found (*dup = 1), -1 = full/overflow. */
static int idpool_insert(IdPool *P, const char *s, uint64_t h,
                         uint32_t *out_off, int *dup) {
    const uint32_t mask = ID_TABLE_SIZE - 1;
    uint32_t idx = (uint32_t)h & mask;
    *dup = 0;
    for (uint32_t k = 0; k < ID_TABLE_SIZE; k++) {
        IdSlot *slot = &P->tab[(idx + k) & mask];
        if (!slot->used) {
            size_t n = strlen(s) + 1;
            if (P->pool_len + n > P->pool_cap) return -1;
            slot->used = 1;
            slot->hash = h;
            slot->off = (uint32_t)P->pool_len;
            memcpy(P->pool + P->pool_len, s, n);
            *out_off = slot->off;
            P->pool_len += n;
            if (k > 0) P->bucket_probes++;
            return 1;
        }
        if (slot->hash == h) {
            if (strcmp(P->pool + slot->off, s) == 0) { *dup = 1; return 0; }
            P->hash_value_collisions++;
        }
    }
    return -1;
}

static void test_id_stress(void) {
    const int N = ID_STRESS_N;
    static const char *types[5] = { "SV", "SVI", "SVIL", "PDc", "GR" };
    char *pool = (char *)malloc((size_t)N * 22u);
    IdSlot *tab = (IdSlot *)calloc(ID_TABLE_SIZE, sizeof(IdSlot));
    uint32_t *tb  = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *bb  = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *pp  = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *ii  = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *off = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    CHECK(pool && tab && tb && bb && pp && ii && off);
    if (!(pool && tab && tb && bb && pp && ii && off)) {
        free(pool); free(tab); free(tb); free(bb); free(pp); free(ii); free(off);
        return;
    }

    IdPool P;
    P.tab = tab; P.pool = pool; P.pool_cap = (size_t)N * 22u;
    P.pool_len = 0; P.bucket_probes = 0; P.hash_value_collisions = 0;

    uint64_t st = 0x9E3779B97F4A7C15ULL;
    int inserted = 0, dup_retries = 0, failures = 0;
    for (int i = 0; i < N; i++) {
        NeuroIdParts p;
        char buf[32];
        int ok = 0;
        memset(&p, 0, sizeof(p));
        strcpy(p.type, types[i % 5]);
        p.batch  = (uint32_t)(neuro_splitmix64(&st) % 1679616ULL);
        p.parent = (uint32_t)(neuro_splitmix64(&st) % 1679616ULL);
        p.indiv  = (uint32_t)neuro_splitmix64(&st);
        for (int attempt = 0; attempt < 8; attempt++) {
            uint32_t o = 0;
            int dup = 0;
            if (neuro_id_format(&p, buf, sizeof(buf)) != NEURO_OK) break;
            int r = idpool_insert(&P, buf, neuro_fnv1a64(buf), &o, &dup);
            if (r == 1) {
                tb[i] = neuro_type_code(p.type);
                bb[i] = p.batch; pp[i] = p.parent; ii[i] = p.indiv; off[i] = o;
                inserted++; ok = 1;
                break;
            }
            if (r == 0 && dup) { dup_retries++; p.indiv = (uint32_t)neuro_splitmix64(&st); continue; }
            break;
        }
        if (!ok) { failures++; break; }
    }
    CHECK(failures == 0);
    CHECK(inserted == N);

    /* round trip: parse -> format must reproduce the pooled string and fields */
    int bad = 0;
    for (int i = 0; i < inserted; i++) {
        const char *s = pool + off[i];
        NeuroIdParts q;
        char buf2[32];
        memset(&q, 0, sizeof(q));
        if (neuro_id_parse(s, &q) != NEURO_OK) { bad++; continue; }
        if (neuro_id_format(&q, buf2, sizeof(buf2)) != NEURO_OK) { bad++; continue; }
        if (strcmp(buf2, s) != 0) bad++;
        if (q.batch != bb[i] || q.parent != pp[i] || q.indiv != ii[i]) bad++;
        if (neuro_type_code(q.type) != tb[i]) bad++;
    }
    CHECK(bad == 0);

    /* forced duplicate: second insert of the same string must be detected,
     * then a new INDIV must succeed (spec/id_rules.md §3 retry path) */
    {
        NeuroIdParts p;
        char buf[32];
        uint32_t o = 0;
        int dup = 0, r;
        memset(&p, 0, sizeof(p));
        strcpy(p.type, "SVI");
        p.batch = 42u; p.parent = 7u; p.indiv = 123456789u;
        CHECK(neuro_id_format(&p, buf, sizeof(buf)) == NEURO_OK);
        r = idpool_insert(&P, buf, neuro_fnv1a64(buf), &o, &dup);
        CHECK(r == 1);
        r = idpool_insert(&P, buf, neuro_fnv1a64(buf), &o, &dup);
        CHECK(r == 0 && dup == 1);
        p.indiv = 123456790u;
        CHECK(neuro_id_format(&p, buf, sizeof(buf)) == NEURO_OK);
        r = idpool_insert(&P, buf, neuro_fnv1a64(buf), &o, &dup);
        CHECK(r == 1);
    }

    printf("  id stress: n=%d inserted=%d bucket_probes=%d hash_value_collisions=%d dup_retries=%d bad=%d\n",
           N, inserted, P.bucket_probes, P.hash_value_collisions, dup_retries, bad);
    CHECK(P.hash_value_collisions == 0);

    free(pool); free(tab); free(tb); free(bb); free(pp); free(ii); free(off);
}

/* ----------------------------------------------------- seed independence
 * 8x8 contingency table over the top 3 bits of two streams, N = 100k pairs.
 * df = 49; critical value at p = 1e-3 is about 86.7, we require < 92.
 */
static double chi2_pair(uint64_t *a, uint64_t *b, int n) {
    long cnt[8][8];
    double row[8] = {0}, col[8] = {0};
    memset(cnt, 0, sizeof(cnt));
    for (int i = 0; i < n; i++) {
        uint64_t va = neuro_splitmix64(a);
        uint64_t vb = neuro_splitmix64(b);
        int ia = (int)((va >> 61) & 7u);
        int ib = (int)((vb >> 61) & 7u);
        cnt[ia][ib]++;
    }
    double N = (double)n;
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            row[i] += (double)cnt[i][j];
            col[j] += (double)cnt[i][j];
        }
    }
    double chi = 0.0;
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            double e = row[i] * col[j] / N;
            double d = (double)cnt[i][j] - e;
            chi += d * d / e;
        }
    }
    return chi;
}

static void test_seed_independence(void) {
    NeuroSeedBundle b;
    neuro_seed_bundle_init(&b, 777u);
    double c_sw = chi2_pair(&b.structure, &b.weight, ID_STRESS_N);
    double c_sn = chi2_pair(&b.structure, &b.noise, ID_STRESS_N);
    double c_wn = chi2_pair(&b.weight, &b.noise, ID_STRESS_N);
    double c_st = chi2_pair(&b.structure, &b.trial_order, ID_STRESS_N);
    printf("  seed chi2: s-w=%.2f s-n=%.2f w-n=%.2f s-t=%.2f (df=49, crit=92.0)\n",
           c_sw, c_sn, c_wn, c_st);
    CHECK(c_sw < 92.0);
    CHECK(c_sn < 92.0);
    CHECK(c_wn < 92.0);
    CHECK(c_st < 92.0);
}

/* ---------------------------------------------------------------- PDc decode
 * 10 classes x 20 neurons; true class fires at 0.08/tick, others 0.03/tick,
 * T_dec = 50. Offline classification error must be < 5%.
 */
static void test_pdc(void) {
    enum { C = 10, PER = 20, NN = C * PER, TDEC = 50, TRIALS = 300 };
    PdcNeuron tab[NN];
    static uint8_t spikes[TDEC * NN];
    uint32_t counts[NN];
    float post[C];
    PdcDecoder d;
    uint64_t rnd = 20261129u;
    int errors = 0;

    for (int c = 0; c < C; c++) {
        for (int k = 0; k < PER; k++) {
            PdcNeuron *r = &tab[c * PER + k];
            r->neuron = (uint32_t)(c * PER + k);
            r->class_id = (uint32_t)c;
            r->weight = 1.0f;
            r->baseline = 0.03f;
        }
    }
    CHECK(neuro_pdc_init(&d, tab, NN, C, TDEC) == NEURO_OK);
    CHECK(neuro_pdc_init(&d, tab, NN, 0, TDEC) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_init(&d, tab, NN, C, 0) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_init(&d, tab, NN, C, TDEC) == NEURO_OK);

    for (int t = 0; t < TRIALS; t++) {
        int truec = (int)(neuro_splitmix64(&rnd) % (uint64_t)C);
        for (int tick = 0; tick < TDEC; tick++) {
            for (int n = 0; n < NN; n++) {
                double rate = (n / PER == truec) ? 0.08 : 0.03;
                spikes[(size_t)tick * NN + n] =
                    (neuro_rng_uniform01(&rnd) < rate) ? (uint8_t)1 : (uint8_t)0;
            }
        }
        int rc = neuro_pdc_decode_spikes(&d, spikes, NN, TDEC, counts, post);
        if (rc != NEURO_OK) { errors = TRIALS; break; }
        if (neuro_pdc_argmax(post, C) != truec) errors++;
    }
    double err_rate = (double)errors / (double)TRIALS;
    printf("  pdc: trials=%d errors=%d err_rate=%.4f (need <0.05)\n",
           TRIALS, errors, err_rate);
    CHECK(err_rate < 0.05);

    /* baseline subtraction: unequal population sizes, pure baseline counts */
    {
        PdcNeuron tab2[60];
        uint32_t counts2[60];
        float post2[2];
        PdcDecoder d2;
        for (int i = 0; i < 60; i++) {
            tab2[i].neuron = (uint32_t)i;
            tab2[i].class_id = (i < 40) ? 0u : 1u;
            tab2[i].weight = 1.0f;
            tab2[i].baseline = 0.03f;
            counts2[i] = 1u;   /* below baseline * T_dec = 1.5 -> drive rectified to 0 */
        }
        CHECK(neuro_pdc_init(&d2, tab2, 60, 2, TDEC) == NEURO_OK);
        CHECK(neuro_pdc_decode_counts(&d2, counts2, post2) == NEURO_OK);
        CHECK(fabsf(post2[0] - 0.5f) < 1e-4f);
        CHECK(fabsf(post2[1] - 0.5f) < 1e-4f);
        CHECK(neuro_pdc_decode_counts(&d2, counts2, NULL) == NEURO_E_BAD_ARG);
        CHECK(neuro_pdc_argmax(post2, 0) == -1);
    }
}

int main(void) {
    printf("M0 acceptance test\n");
    test_seed();
    test_seed_independence();
    test_id();
    test_id_stress();
    test_layout();
    test_container();
    test_er_isolation();
    test_pdc();

    printf("checks=%d failed=%d\n", g_checks, g_fail);
    if (g_fail == 0) printf("M0 OK\n");
    return g_fail == 0 ? 0 : 1;
}
