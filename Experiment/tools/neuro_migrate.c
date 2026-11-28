/* migrate：容器版本门控与一致性校验（v1 无历史版本，迁移为校验语义）。
 *
 * 用法：neuro_migrate <container.neuro>
 * 退出码：0 通过；1 容器非法；2 用法错误；4 拒绝（版本过新）。
 */
#include <stdio.h>
#include <string.h>

#include "neuro_io.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: neuro_migrate <container.neuro>\n");
        return 2;
    }

    NeuroMapped m;
    int rc = neuro_io_open(argv[1], &m, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc == NEURO_E_FORMAT_TOO_NEW) {
        fprintf(stderr, "migrate: refuse, container format is newer than supported\n");
        return 4;
    }
    if (rc != NEURO_OK) {
        fprintf(stderr, "migrate: invalid container: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        return 1;
    }

    const NeuroBlockEntry *w = neuro_io_block(&m, NEURO_BLOCK_WEIGHT);
    uint64_t syn = 0;
    if (w && w->elem_size == (uint32_t)sizeof(SynapseHot))
        syn = w->raw_size / (uint64_t)sizeof(SynapseHot);

    printf("migrate: ok format_version=%u block_count=%u synapses=%llu bytes=%llu crc=ok\n",
           (unsigned)m.header.format_version, (unsigned)m.block_count,
           (unsigned long long)syn, (unsigned long long)m.size);

    neuro_io_close(&m);
    return 0;
}