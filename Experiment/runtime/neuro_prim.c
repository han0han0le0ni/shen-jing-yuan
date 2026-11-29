#include "neuro_prim.h"
#include "neuro_io.h"

#include <stdio.h>
#include <string.h>

uint32_t neuro_prim_abi_version(void) { return NEURO_PRIM_ABI_VERSION; }

uint64_t neuro_prim_bytes(void) {
    return (uint64_t)NEURO_PRIM_COUNT * (uint64_t)sizeof(NeuroPrimRecord);
}

int neuro_prim_write(void *blk, uint64_t bytes) {
    if (!blk || bytes < neuro_prim_bytes()) return NEURO_E_BAD_ARG;
    NeuroPrimRecord *r = (NeuroPrimRecord *)blk;
    memset(blk, 0, (size_t)neuro_prim_bytes());
    for (uint32_t i = 0; i < NEURO_PRIM_COUNT; i++) {
        r[i].class_id = i;
        r[i].primitive_id = i + 1u;
        snprintf(r[i].display_name, sizeof(r[i].display_name), "label_%u", i);
    }
    return NEURO_OK;
}

int neuro_prim_load(const void *blk, uint64_t bytes,
                    NeuroPrimRecord out[NEURO_PRIM_COUNT]) {
    if (!blk || !out || bytes < neuro_prim_bytes()) return NEURO_E_BAD_ARG;
    memcpy(out, blk, (size_t)neuro_prim_bytes());
    for (uint32_t i = 0; i < NEURO_PRIM_COUNT; i++) {
        if (out[i].class_id != i) return NEURO_E_STATE_CORRUPT;
        out[i].display_name[sizeof(out[i].display_name) - 1] = '\0';
    }
    return NEURO_OK;
}
