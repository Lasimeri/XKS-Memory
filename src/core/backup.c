/* backup.c: live-safe atomic single-file .art archive backup and idempotent cross-store merge
 * backed by zero-SQLite Artichoke. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

xksm_status xksm_backup(xksm *x, const char *dest_path, xksm_backup_report *report)
{
    if (!x || !x->art || !dest_path || !*dest_path)
        return x ? xksm__fail(x, XKSM_EINVAL, "backup: bad argument") : XKSM_EINVAL;
    xksm_status rc = art_backup_archive(x->art, dest_path, report);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "%s", art_errmsg(x->art));
    return XKSM_OK;
}

xksm_status xksm_merge_from(xksm *x, const char *src_path, size_t *added, size_t *skipped)
{
    if (added)
        *added = 0;
    if (skipped)
        *skipped = 0;
    if (!x || !x->art || !src_path || !*src_path)
        return x ? xksm__fail(x, XKSM_EINVAL, "merge: bad argument") : XKSM_EINVAL;
    size_t n_add = 0, n_skip = 0;
    xksm_status rc = art_merge_from(x->art, src_path, &n_add, &n_skip);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "%s", art_errmsg(x->art));
    if (n_add)
        xksm__cache_records_delta(x, (int64_t)n_add);
    if (added)
        *added = n_add;
    if (skipped)
        *skipped = n_skip;
    return XKSM_OK;
}
