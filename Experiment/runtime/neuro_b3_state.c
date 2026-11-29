#include "neuro_b3_state.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neuro_io.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <io.h>
#else
#  include <unistd.h>
#endif

static const uint8_t k_state_magic[8] = { 'N','D','B','3','S','T','0','2' };

/* M9.1：侧车写入的崩溃注入点；未设 NEURO_FAULT 时行为不变。 */
static void m9_fault(const char *point) {
    const char *v = getenv("NEURO_FAULT");
    if (v && strcmp(v, point) == 0) {
        fflush(NULL);
        _exit(137);
    }
}

#pragma pack(push, 1)
typedef struct {
    uint8_t  magic[8];          /* "NDB3ST02" */
    uint32_t version;
    uint32_t header_size;
    uint32_t abi_version;
    uint32_t stage;
    uint32_t n_pairs;
    uint32_t n_units;
    uint32_t n_lab;
    uint32_t t_steps;
    uint64_t seed[NEURO_B3_STATE_STREAMS];
    uint64_t stream[NEURO_B3_STATE_STREAMS];
    uint32_t crc_weight;
    uint32_t crc_slots;
    uint32_t crc_decoder;
    uint32_t reserved0;
    uint64_t container_bytes;
    uint8_t  config_digest[8];
    double   before;
    double   ece_before;
    double   clean_before;
    double   mean_rate_top;
    double   active_units;
    float    temp_before;
    uint32_t writes_online;
    uint32_t writes_sleep;
    uint32_t writes_refresh;
    uint32_t reserved1;
    uint32_t writes_round[NEURO_B3_STATE_ROUNDS];
    uint32_t payload_crc;
} NeuroB3StateHeader;
#pragma pack(pop)

_Static_assert(sizeof(NeuroB3StateHeader) == NEURO_B3_STATE_BYTES,
               "NeuroB3StateHeader size");
_Static_assert(offsetof(NeuroB3StateHeader, payload_crc) == 260,
               "payload_crc offset");
_Static_assert(offsetof(NeuroB3StateHeader, stream) == 72, "stream offset");
_Static_assert(offsetof(NeuroB3StateHeader, config_digest) == 128,
               "config_digest offset");

size_t neuro_b3_state_bytes(void) { return (size_t)NEURO_B3_STATE_BYTES; }

uint32_t neuro_b3_state_abi_version(void) { return NEURO_B3_STATE_ABI_VERSION; }

int neuro_b3_state_encode(const NeuroB3State *s, uint8_t **buf, size_t *len) {
    if (!s || !buf || !len) return NEURO_E_BAD_ARG;
    *buf = NULL;
    *len = 0;
    if (s->n_pairs != NEURO_B3_STATE_N_PAIRS ||
        s->n_units != NEURO_B3_STATE_N_UNITS ||
        s->n_lab != NEURO_B3_STATE_N_LAB ||
        s->t_steps != NEURO_B3_STATE_T_STEPS)
        return NEURO_E_BAD_ARG;
    if (s->stage < 1u || s->stage > 3u) return NEURO_E_BAD_ARG;

    uint8_t *b = (uint8_t *)calloc(1, (size_t)NEURO_B3_STATE_BYTES);
    if (!b) return NEURO_E_IO;

    NeuroB3StateHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, k_state_magic, 8);
    h.version = NEURO_B3_STATE_VERSION;
    h.header_size = (uint32_t)sizeof(NeuroB3StateHeader);
    h.abi_version = NEURO_B3_STATE_ABI_VERSION;
    h.stage = s->stage;
    h.n_pairs = s->n_pairs;
    h.n_units = s->n_units;
    h.n_lab = s->n_lab;
    h.t_steps = s->t_steps;
    memcpy(h.seed, s->seed, sizeof(h.seed));
    memcpy(h.stream, s->stream, sizeof(h.stream));
    h.crc_weight = s->crc_weight;
    h.crc_slots = s->crc_slots;
    h.crc_decoder = s->crc_decoder;
    h.container_bytes = s->container_bytes;
    memcpy(h.config_digest, s->config_digest, 8);
    h.before = s->before;
    h.ece_before = s->ece_before;
    h.clean_before = s->clean_before;
    h.mean_rate_top = s->mean_rate_top;
    h.active_units = s->active_units;
    h.temp_before = s->temp_before;
    h.writes_online = s->writes_online;
    h.writes_sleep = s->writes_sleep;
    h.writes_refresh = s->writes_refresh;
    memcpy(h.writes_round, s->writes_round, sizeof(h.writes_round));

    memcpy(b, &h, sizeof(h));
    uint32_t crc = neuro_crc32(0, b, (size_t)offsetof(NeuroB3StateHeader, payload_crc));
    memcpy(b + offsetof(NeuroB3StateHeader, payload_crc), &crc, sizeof(crc));

    *buf = b;
    *len = (size_t)NEURO_B3_STATE_BYTES;
    return NEURO_OK;
}

int neuro_b3_state_write(const char *path, const uint8_t *buf, size_t len) {
    if (!path || !buf) return NEURO_E_BAD_ARG;
    if (len != (size_t)NEURO_B3_STATE_BYTES) return NEURO_E_BAD_ARG;

    size_t tlen = strlen(path) + 5;
    char *tmp = (char *)malloc(tlen);
    if (!tmp) return NEURO_E_IO;
    snprintf(tmp, tlen, "%s.tmp", path);

    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); return NEURO_E_IO; }
    int ok = fwrite(buf, 1, len, f) == len;
    if (ok) ok = fflush(f) == 0;
#ifdef _WIN32
    if (ok && _commit(_fileno(f)) != 0) ok = 0;
#else
    if (ok && fsync(fileno(f)) != 0) ok = 0;
#endif
    if (fclose(f) != 0) ok = 0;

    if (ok) m9_fault("state_after_temp");
    if (ok) {
#ifdef _WIN32
        if (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            ok = 0;
#else
        if (rename(tmp, path) != 0) ok = 0;
#endif
    }
    if (ok) m9_fault("state_after_rename");
    if (!ok) remove(tmp);
    free(tmp);
    return ok ? NEURO_OK : NEURO_E_IO;
}

int neuro_b3_state_read(const char *path, NeuroB3State *out) {
    if (!path || !out) return NEURO_E_BAD_ARG;
    memset(out, 0, sizeof(*out));

    FILE *f = fopen(path, "rb");
    if (!f) return NEURO_E_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NEURO_E_IO; }
    long sz = ftell(f);
    if (sz != (long)NEURO_B3_STATE_BYTES) { fclose(f); return NEURO_E_STATE_CORRUPT; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NEURO_E_IO; }

    NeuroB3StateHeader h;
    size_t got = fread(&h, 1, sizeof(h), f);
    fclose(f);
    if (got != sizeof(h)) return NEURO_E_STATE_CORRUPT;

    if (memcmp(h.magic, k_state_magic, 8) != 0) return NEURO_E_STATE_CORRUPT;
    if (h.version != NEURO_B3_STATE_VERSION ||
        h.header_size != (uint32_t)sizeof(NeuroB3StateHeader) ||
        h.abi_version != NEURO_B3_STATE_ABI_VERSION)
        return NEURO_E_UNSUPPORTED;
    if (h.n_pairs != NEURO_B3_STATE_N_PAIRS ||
        h.n_units != NEURO_B3_STATE_N_UNITS ||
        h.n_lab != NEURO_B3_STATE_N_LAB ||
        h.t_steps != NEURO_B3_STATE_T_STEPS)
        return NEURO_E_STATE_CORRUPT;
    if (h.stage < 1u || h.stage > 3u) return NEURO_E_STATE_CORRUPT;
    if (h.reserved0 != 0u || h.reserved1 != 0u) return NEURO_E_STATE_CORRUPT;

    uint32_t crc = neuro_crc32(0, (const uint8_t *)&h,
                               (size_t)offsetof(NeuroB3StateHeader, payload_crc));
    if (crc != h.payload_crc) return NEURO_E_STATE_CORRUPT;

    out->stage = h.stage;
    out->n_pairs = h.n_pairs;
    out->n_units = h.n_units;
    out->n_lab = h.n_lab;
    out->t_steps = h.t_steps;
    memcpy(out->seed, h.seed, sizeof(out->seed));
    memcpy(out->stream, h.stream, sizeof(out->stream));
    out->crc_weight = h.crc_weight;
    out->crc_slots = h.crc_slots;
    out->crc_decoder = h.crc_decoder;
    out->container_bytes = h.container_bytes;
    memcpy(out->config_digest, h.config_digest, 8);
    out->before = h.before;
    out->ece_before = h.ece_before;
    out->clean_before = h.clean_before;
    out->mean_rate_top = h.mean_rate_top;
    out->active_units = h.active_units;
    out->temp_before = h.temp_before;
    out->writes_online = h.writes_online;
    out->writes_sleep = h.writes_sleep;
    out->writes_refresh = h.writes_refresh;
    memcpy(out->writes_round, h.writes_round, sizeof(out->writes_round));
    return NEURO_OK;
}
