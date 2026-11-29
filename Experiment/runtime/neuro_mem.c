#include "neuro_mem.h"
#include "neuro_io.h"

#include <string.h>

uint32_t neuro_mem_abi_version(void) { return NEURO_MEM_ABI_VERSION; }

static const uint8_t k_slot_magic[8] = { 'N','D','M','7','S','L','O','T' };
static const uint8_t k_dec_magic[8]  = { 'N','D','M','7','D','E','C','1' };

uint64_t neuro_mem_slots_bytes(uint32_t n_pairs, uint32_t n_units) {
    return (uint64_t)sizeof(NeuroMemSlotHeader) +
           (uint64_t)n_pairs * 4ull +
           (uint64_t)n_pairs * (uint64_t)n_units * 4ull;
}

uint64_t neuro_dec_state_bytes(uint32_t n_units, uint32_t n_classes) {
    return (uint64_t)sizeof(NeuroDecStateHeader) +
           (uint64_t)n_units * 4ull +
           (uint64_t)n_classes * (uint64_t)n_units * 4ull;
}

int neuro_mem_init_block(void *blk, uint64_t bytes,
                         uint32_t n_pairs, uint32_t n_units,
                         uint32_t t_steps, uint32_t code_kind) {
    if (!blk) return NEURO_E_BAD_ARG;
    if (bytes < neuro_mem_slots_bytes(n_pairs, n_units)) return NEURO_E_BAD_ARG;

    memset(blk, 0, (size_t)bytes);
    NeuroMemSlotHeader *h = (NeuroMemSlotHeader *)blk;
    memcpy(h->magic, k_slot_magic, 8);
    h->version = NEURO_MEM_SLOT_VERSION;
    h->n_pairs = n_pairs;
    h->n_units = n_units;
    h->t_steps = t_steps;
    h->code_kind = code_kind;
    h->stage = NEURO_B3_STAGE_BUILT;
    h->labels_bytes = n_pairs * 4u;
    h->codes_bytes = n_pairs * n_units * 4u;
    h->payload_crc = 0;
    return NEURO_OK;
}

int neuro_mem_payload(void *blk, uint64_t bytes,
                      uint32_t **labels_out, float **codes_out) {
    if (!blk) return NEURO_E_BAD_ARG;
    NeuroMemSlotHeader *h = (NeuroMemSlotHeader *)blk;
    if (memcmp(h->magic, k_slot_magic, 8) != 0) return NEURO_E_STATE_CORRUPT;
    uint64_t need = neuro_mem_slots_bytes(h->n_pairs, h->n_units);
    if (bytes < need) return NEURO_E_STATE_CORRUPT;
    uint8_t *p = (uint8_t *)blk + sizeof(NeuroMemSlotHeader);
    if (labels_out) *labels_out = (uint32_t *)p;
    if (codes_out) *codes_out = (float *)(p + (uint64_t)h->n_pairs * 4ull);
    return NEURO_OK;
}

int neuro_mem_commit(void *blk, uint64_t bytes, uint32_t stage) {
    if (!blk) return NEURO_E_BAD_ARG;
    NeuroMemSlotHeader *h = (NeuroMemSlotHeader *)blk;
    if (memcmp(h->magic, k_slot_magic, 8) != 0) return NEURO_E_STATE_CORRUPT;
    uint64_t need = neuro_mem_slots_bytes(h->n_pairs, h->n_units);
    if (bytes < need) return NEURO_E_STATE_CORRUPT;
    const uint8_t *p = (const uint8_t *)blk + sizeof(NeuroMemSlotHeader);
    uint32_t crc = 0;
    if (h->labels_bytes) crc = neuro_crc32(crc, p, h->labels_bytes);
    if (h->codes_bytes) crc = neuro_crc32(crc, p + h->labels_bytes, h->codes_bytes);
    h->payload_crc = crc;
    h->stage = stage;
    return NEURO_OK;
}

int neuro_mem_load(const void *blk, uint64_t bytes,
                   uint32_t n_pairs, uint32_t n_units, uint32_t t_steps,
                   const uint32_t **labels_out, const float **codes_out,
                   uint32_t *stage_out) {
    if (!blk) return NEURO_E_BAD_ARG;
    const NeuroMemSlotHeader *h = (const NeuroMemSlotHeader *)blk;
    if (memcmp(h->magic, k_slot_magic, 8) != 0) return NEURO_E_STATE_CORRUPT;
    if (h->version != NEURO_MEM_SLOT_VERSION) return NEURO_E_STATE_MISMATCH;
    if (h->n_pairs != n_pairs || h->n_units != n_units || h->t_steps != t_steps)
        return NEURO_E_STATE_MISMATCH;
    if (bytes < neuro_mem_slots_bytes(h->n_pairs, h->n_units))
        return NEURO_E_STATE_CORRUPT;
    if (h->labels_bytes != h->n_pairs * 4u ||
        h->codes_bytes != h->n_pairs * h->n_units * 4u)
        return NEURO_E_STATE_CORRUPT;

    const uint8_t *p = (const uint8_t *)blk + sizeof(NeuroMemSlotHeader);
    uint32_t crc = 0;
    crc = neuro_crc32(crc, p, h->labels_bytes);
    crc = neuro_crc32(crc, p + h->labels_bytes, h->codes_bytes);
    if (crc != h->payload_crc) return NEURO_E_STATE_CORRUPT;

    if (labels_out) *labels_out = (const uint32_t *)p;
    if (codes_out) *codes_out = (const float *)(p + (uint64_t)h->n_pairs * 4ull);
    if (stage_out) *stage_out = h->stage;
    return NEURO_OK;
}

int neuro_mem_get_stage(const void *blk, uint64_t bytes, uint32_t *stage_out) {
    if (!blk) return NEURO_E_BAD_ARG;
    const NeuroMemSlotHeader *h = (const NeuroMemSlotHeader *)blk;
    if (memcmp(h->magic, k_slot_magic, 8) != 0) return NEURO_E_STATE_CORRUPT;
    if (bytes < sizeof(NeuroMemSlotHeader)) return NEURO_E_STATE_CORRUPT;
    if (stage_out) *stage_out = h->stage;
    return NEURO_OK;
}

int neuro_dec_init_block(void *blk, uint64_t bytes,
                         uint32_t n_units, uint32_t n_classes) {
    if (!blk) return NEURO_E_BAD_ARG;
    if (bytes < neuro_dec_state_bytes(n_units, n_classes)) return NEURO_E_BAD_ARG;

    memset(blk, 0, (size_t)bytes);
    NeuroDecStateHeader *h = (NeuroDecStateHeader *)blk;
    memcpy(h->magic, k_dec_magic, 8);
    h->version = NEURO_DEC_STATE_VERSION;
    h->n_units = n_units;
    h->n_classes = n_classes;
    h->temperature = 0.0f;
    h->ece = 0.0f;
    h->stage = NEURO_B3_STAGE_BUILT;
    h->idf_applied = 0;
    h->idf_bytes = n_units * 4u;
    h->rows_bytes = n_classes * n_units * 4u;

    /* idf 初始为全 1，便于第一次同步前的读取。 */
    float *idf = (float *)((uint8_t *)blk + sizeof(NeuroDecStateHeader));
    for (uint32_t u = 0; u < n_units; u++) idf[u] = 1.0f;
    const uint8_t *p = (const uint8_t *)blk + sizeof(NeuroDecStateHeader);
    uint32_t crc = 0;
    crc = neuro_crc32(crc, p, h->idf_bytes);
    crc = neuro_crc32(crc, p + h->idf_bytes, h->rows_bytes);
    h->payload_crc = crc;
    return NEURO_OK;
}

int neuro_dec_write(void *blk, uint64_t bytes,
                    const float *idf, const float *rows,
                    float temp, float ece, uint32_t stage, uint32_t idf_applied) {
    if (!blk || !idf || !rows) return NEURO_E_BAD_ARG;
    NeuroDecStateHeader *h = (NeuroDecStateHeader *)blk;
    if (memcmp(h->magic, k_dec_magic, 8) != 0) return NEURO_E_STATE_CORRUPT;
    if (bytes < neuro_dec_state_bytes(h->n_units, h->n_classes))
        return NEURO_E_STATE_CORRUPT;

    uint8_t *p = (uint8_t *)blk + sizeof(NeuroDecStateHeader);
    memcpy(p, idf, (size_t)h->idf_bytes);
    memcpy(p + h->idf_bytes, rows, (size_t)h->rows_bytes);
    uint32_t crc = 0;
    crc = neuro_crc32(crc, p, h->idf_bytes);
    crc = neuro_crc32(crc, p + h->idf_bytes, h->rows_bytes);
    h->payload_crc = crc;
    h->temperature = temp;
    h->ece = ece;
    h->stage = stage;
    h->idf_applied = idf_applied;
    return NEURO_OK;
}

int neuro_dec_load(const void *blk, uint64_t bytes,
                   uint32_t n_units, uint32_t n_classes,
                   const float **idf_out, const float **rows_out,
                   float *temp_out, float *ece_out,
                   uint32_t *stage_out, uint32_t *idf_applied_out) {
    if (!blk) return NEURO_E_BAD_ARG;
    const NeuroDecStateHeader *h = (const NeuroDecStateHeader *)blk;
    if (memcmp(h->magic, k_dec_magic, 8) != 0) return NEURO_E_STATE_CORRUPT;
    if (h->version != NEURO_DEC_STATE_VERSION) return NEURO_E_STATE_MISMATCH;
    if (h->n_units != n_units || h->n_classes != n_classes)
        return NEURO_E_STATE_MISMATCH;
    if (bytes < neuro_dec_state_bytes(h->n_units, h->n_classes))
        return NEURO_E_STATE_CORRUPT;
    if (h->idf_bytes != h->n_units * 4u ||
        h->rows_bytes != h->n_classes * h->n_units * 4u)
        return NEURO_E_STATE_CORRUPT;

    const uint8_t *p = (const uint8_t *)blk + sizeof(NeuroDecStateHeader);
    uint32_t crc = 0;
    crc = neuro_crc32(crc, p, h->idf_bytes);
    crc = neuro_crc32(crc, p + h->idf_bytes, h->rows_bytes);
    if (crc != h->payload_crc) return NEURO_E_STATE_CORRUPT;

    if (idf_out) *idf_out = (const float *)p;
    if (rows_out) *rows_out = (const float *)(p + h->idf_bytes);
    if (temp_out) *temp_out = h->temperature;
    if (ece_out) *ece_out = h->ece;
    if (stage_out) *stage_out = h->stage;
    if (idf_applied_out) *idf_applied_out = h->idf_applied;
    return NEURO_OK;
}
