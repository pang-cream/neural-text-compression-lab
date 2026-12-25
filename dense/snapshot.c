/* Read each final LibNC coefficient once, immediately before the model is freed.
   The worker's private directory is created by dense.stack.run_models. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libnc.h"

void __real_nc_param_list_end(NCParamList *);

static int dump_coefficients(NCParamList *pl) {
    FILE *data = fopen("final-weights.bin", "wbx");
    if (!data) return -1;
    FILE *meta = fopen("final-weights.tsv", "wx");
    if (!meta) {
        fclose(data);
        return -1;
    }
    int status = 0;
    struct list_head *el;
    list_for_each(el, &pl->param_list) {
        NCParam *p = list_entry(el, NCParam, link);
        if (!p->pval || !*p->pval || !p->name || strpbrk(p->name, "\r\n\t")) {
            status = -1;
            break;
        }
        NCTensor *value = nc_make_contiguous(nc_tensor_to_cpu_device(nc_dup_tensor(*p->pval)));
        const NCTypeEnum kind = nc_tensor_get_item_type(value);
        const char *dtype = kind == NC_TYPE_F32 ? "F32" :
                            kind == NC_TYPE_BF16 ? "BF16" :
                            kind == NC_TYPE_F16 ? "F16" : NULL;
        const int rank = nc_tensor_get_n_dims(value);
        if (!dtype || rank < 0 || rank > NC_N_DIMS_MAX || !nc_tensor_is_contiguous(value)) {
            nc_free_tensor(value);
            status = -1;
            break;
        }
        const size_t width = kind == NC_TYPE_F32 ? 4 : 2;
        size_t n = 1;
        fprintf(meta, "%s\t%s", p->name, dtype);
        /* LibNC dimension zero varies fastest. Save C order with reversed axes. */
        for (int i = rank - 1; i >= 0; --i) {
            size_t dim = nc_tensor_get_dim(value, i);
            if (!dim || n > SIZE_MAX / dim) { status = -1; break; }
            n *= dim;
            fprintf(meta, "\t%zu", dim);
        }
        fputc('\n', meta);
        if (status || ferror(meta) || n > SIZE_MAX / width ||
            fwrite(nc_tensor_get_ptr(value, NULL), width, n, data) != n)
            status = -1;
        nc_free_tensor(value);
        if (status) break;
    }
    if (fclose(data)) status = -1;
    if (fclose(meta)) status = -1;
    return status;
}

void __wrap_nc_param_list_end(NCParamList *pl) {
    if (getenv("BRG_EXPORT_COEFS"))
        fprintf(stderr, "\ncoefficient_export=%s\n", dump_coefficients(pl) ? "failed" : "ok");
    __real_nc_param_list_end(pl);
}
