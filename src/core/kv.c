/* kv.c: store key-value state and source lookups backed by Artichoke. */
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

xksm_status xksm_kv_put(xksm *x, const char *key, const void *value, size_t len)
{
    if (!x || !x->art || !key || !*key || (!value && len))
        return XKSM_EINVAL;
    xksm_status rc = art_kv_put(x->art, key, value, len);
    return rc == XKSM_OK ? XKSM_OK : xksm__fail(x, rc, "kv put %s: %s", key, art_errmsg(x->art));
}

xksm_status xksm_kv_get(xksm *x, const char *key, void *value, size_t cap, size_t *len)
{
    if (!x || !x->art || !key || !*key || (!value && cap))
        return XKSM_EINVAL;
    xksm_status rc = art_kv_get(x->art, key, value, cap, len);
    if (rc != XKSM_OK && rc != XKSM_ENOTFOUND)
        return xksm__fail(x, rc, "kv get %s: %s", key, art_errmsg(x->art));
    return rc;
}

xksm_status xksm_kv_add(xksm *x, const char *key, int64_t delta, int64_t *out)
{
    if (!x || !x->art || !key || !*key)
        return XKSM_EINVAL;
    xksm_status rc = art_begin(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "kv add %s: %s", key, art_errmsg(x->art));

    int64_t cur = 0;
    char buf[64] = {0};
    size_t n = 0;
    if (art_kv_get(x->art, key, buf, sizeof buf - 1, &n) == XKSM_OK) {
        buf[n < sizeof buf ? n : sizeof buf - 1] = 0;
        cur = strtoll(buf, NULL, 10);
    }
    int64_t nv = cur + delta;
    int len = snprintf(buf, sizeof buf, "%lld", (long long)nv);
    if (len < 0 || (size_t)len >= sizeof buf) {
        art_rollback(x->art);
        return XKSM_EIO;
    }
    rc = art_kv_put(x->art, key, buf, (size_t)len);
    if (rc == XKSM_OK)
        rc = art_commit(x->art);
    else
        art_rollback(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "kv add %s: %s", key, art_errmsg(x->art));
    if (out)
        *out = nv;
    return XKSM_OK;
}

xksm_status xksm_kv_delete(xksm *x, const char *key)
{
    if (!x || !x->art || !key || !*key)
        return XKSM_EINVAL;
    xksm_status rc = art_kv_delete(x->art, key);
    return rc == XKSM_OK ? XKSM_OK
                         : xksm__fail(x, rc, "kv delete %s: %s", key, art_errmsg(x->art));
}

xksm_status xksm_source_info(xksm *x, xksm_id source, char *uri, size_t cap, int64_t *imported_us)
{
    if (!x || !x->art || (!uri && cap))
        return XKSM_EINVAL;
    xksm_status rc = art_source_info(x->art, source, uri, cap, imported_us);
    if (rc != XKSM_OK && rc != XKSM_ENOTFOUND)
        return xksm__fail(x, rc, "source %lld: %s", (long long)source, art_errmsg(x->art));
    return rc;
}
