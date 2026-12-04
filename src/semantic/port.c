/* port.c: memory-mapped semantic port: keys hashed at open, vectors used in place. */
#define _POSIX_C_SOURCE 200809L
#include "port.h"

#include "../core/internal.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct xksm_port {
    const uint8_t *map;
    size_t size, dim, n;
    int64_t mtime_ns; /* identity of the file for derived caches */
    const char **key;
    uint8_t *klen, *bucket;
    const float *vec;
    uint32_t *slot, mask;
};

void xksm__port_close(xksm_port *p)
{
    if (!p)
        return;
    if (p->map)
        munmap((void *)p->map, p->size);
    free(p->key);
    free(p->klen);
    free(p->bucket);
    free(p->slot);
    free(p);
}

xksm_port *xksm__port_open(const char *path)
{
    if (!path || !*path)
        return NULL;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return NULL;
    struct stat st;
    xksm_port *p = calloc(1, sizeof *p);
    if (!p || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) {
        close(fd);
        free(p);
        return NULL;
    }
    p->size = (size_t)st.st_size;
#if defined(__APPLE__)
    p->mtime_ns = (int64_t)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    p->mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
#endif
    void *m = mmap(NULL, p->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        free(p);
        return NULL;
    }
    p->map = m;
    uint32_t d32, n32;
    memcpy(&d32, p->map + 8, 4);
    memcpy(&n32, p->map + 12, 4);
    /* Guard shift overflow (n32 >= 2^30) and absurd dimensions before any allocation. */
    if (memcmp(p->map, "XKSMPRT1", 8) || !d32 || !n32 || d32 > 65536u || n32 >= 0x40000000u) {
        xksm__port_close(p);
        return NULL;
    }
    p->dim = d32;
    p->n = n32;
    /* Check dim * n * sizeof(float) against file size before allocating hash tables. */
    if (p->n > p->size / (sizeof(float) * p->dim)) {
        xksm__port_close(p);
        return NULL;
    }
    p->key = malloc(sizeof *p->key * p->n);
    p->klen = malloc(p->n);
    p->bucket = malloc(p->n);
    uint32_t cap = 1;
    while (cap < 2u * n32)
        cap <<= 1;
    p->mask = cap - 1;
    p->slot = calloc(cap, sizeof *p->slot);
    if (!p->key || !p->klen || !p->bucket || !p->slot) {
        xksm__port_close(p);
        return NULL;
    }
    size_t off = 16;
    for (size_t i = 0; i < p->n; ++i) {
        if (p->size - off < 2u) {
            xksm__port_close(p);
            return NULL;
        }
        uint8_t b = p->map[off];
        uint8_t kl = p->map[off + 1];
        off += 2u;
        if (kl > p->size - off) {
            xksm__port_close(p);
            return NULL;
        }
        p->bucket[i] = b;
        p->klen[i] = kl;
        p->key[i] = (const char *)p->map + off;
        off += kl;
        uint32_t h = (uint32_t)xksm__fnv64(p->key[i], kl) & p->mask;
        while (p->slot[h])
            h = (h + 1) & p->mask;
        p->slot[h] = (uint32_t)i + 1;
    }
    if (off > SIZE_MAX - 63u) {
        xksm__port_close(p);
        return NULL;
    }
    off = xksm__up64(off);
    size_t vec_bytes = sizeof(float) * p->dim * p->n;
    if (off > p->size || p->size - off != vec_bytes) {
        xksm__port_close(p);
        return NULL;
    }
    p->vec = (const float *)(const void *)(p->map + off);
    return p;
}

size_t xksm__port_dim(const xksm_port *p) { return p ? p->dim : 0; }
size_t xksm__port_size(const xksm_port *p) { return p ? p->n : 0; }
const float *xksm__port_vec(const xksm_port *p, size_t i) { return p->vec + i * p->dim; }
int xksm__port_bucket(const xksm_port *p, size_t i) { return p->bucket[i]; }

int64_t xksm__port_find(const xksm_port *p, const char *s, size_t n)
{
    if (!p || n == 0 || n > 255)
        return -1;
    for (uint32_t h = (uint32_t)xksm__fnv64(s, n) & p->mask; p->slot[h]; h = (h + 1) & p->mask) {
        uint32_t i = p->slot[h] - 1;
        if (p->klen[i] == n && !memcmp(p->key[i], s, n))
            return i;
    }
    return -1;
}

int xksm__port_stop(const char *w, size_t n)
{
    static const char *const stop[] = {
        "the", "and", "for", "are", "was", "were", "with", "that", "this", "from", "into",
        "onto", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "can",
        "could", "should", "would", "will", "shall", "may", "might", "must", "does", "did",
        "done", "doing", "has", "have", "had", "having", "its", "his", "her", "hers", "their",
        "theirs", "our", "ours", "your", "yours", "mine", "you", "they", "them", "she", "him",
        "not", "but", "nor", "yet", "all", "any", "each", "every", "some", "such", "than",
        "then", "there", "here", "about", "above", "below", "after", "before", "over", "under",
        "again", "also", "just", "only", "very", "too", "more", "most", "less", "least", "other",
        "same", "own", "out", "off", "upon", "via", "per", "been", "being", "get", "got", "use",
        "used", "using", "one", "two", "new", "way", "many", "much"};
    if (n < 3)
        return 1;
    size_t digits = 0;
    for (size_t i = 0; i < n; ++i)
        digits += w[i] >= '0' && w[i] <= '9';
    if (digits == n)
        return 1;
    for (size_t i = 0; i < sizeof stop / sizeof *stop; ++i)
        if (strlen(stop[i]) == n && !memcmp(w, stop[i], n))
            return 1;
    return 0;
}

void xksm__port_ident(const xksm_port *p, uint64_t *size, int64_t *mtime_ns)
{
    *size = p ? p->size : 0;
    *mtime_ns = p ? p->mtime_ns : 0;
}
