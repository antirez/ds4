/* This file is compiled only in the standalone quantization lab. At the end
 * of each layer chunk, commands have completed and the activations still
 * belong to this chunk. No change to the running graph's state. */
static bool fit_dump(const char *dir, int layer, const char *name, ds4_gpu_tensor *t,
                     uint32_t first, uint32_t rows, uint32_t width) {
    char path[1024];
    if (snprintf(path,sizeof(path),"%s/%02d.%s",dir,layer,name) >= (int)sizeof(path)) return false;
    FILE *f = fopen(path, first ? "r+b" : "wb");
    size_t bytes = (size_t)rows*width*4;
    void *buf = malloc(bytes);
    bool ok = f && buf && fseeko(f,(off_t)first*width*4,SEEK_SET)==0 &&
        ds4_gpu_tensor_read(t,0,buf,bytes) && fwrite(buf,1,bytes,f)==bytes;
    free(buf);
    if (f && fclose(f)) ok=false;
    return ok;
}

/* Keep only the predicted token and the loss of the observed token when
 * full logits would fill the disk. Target i+1 uses the scores from row i. */
static bool fit_scores(const char *dir, const float *buf, uint32_t first,
                       uint32_t rows, uint32_t width, const int *tokens, uint32_t n) {
    char path[1024];
    if (snprintf(path,sizeof(path),"%s/scores",dir) >= (int)sizeof(path)) return false;
    FILE *f = fopen(path, first ? "a" : "w");
    bool ok = f != NULL;
    for (uint32_t i=0;ok && i<rows && first+i+1<n;i++) {
        const float *v = buf+(size_t)i*width;
        uint32_t best = 0;
        for (uint32_t k=1; k<width; k++) if (v[k]>v[best]) best=k;
        double sum=0;
        for (uint32_t k=0; k<width; k++) sum+=expf(v[k]-v[best]);
        int y=tokens[first+i+1];
        if (y<0 || (uint32_t)y>=width) { ok=false; break; }
        ok = fprintf(f,"%d %u %.9f\n",y,best,(double)v[best]-v[y]+log(sum))>0;
    }
    if (f && fclose(f)) ok=false;
    return ok;
}

static bool fit_compact(const char *dir, ds4_gpu_tensor *t, uint32_t first,
                        uint32_t rows, uint32_t width, const int *tokens, uint32_t n) {
    size_t bytes = (size_t)rows*width*4;
    float *buf = malloc(bytes);
    bool ok = buf && ds4_gpu_tensor_read(t,0,buf,bytes) &&
        fit_scores(dir,buf,first,rows,width,tokens,n);
    free(buf);
    /* Retain the last row for lab.c's check against the normal head. */
    if (ok && first+rows==n) {
        ds4_gpu_tensor *last = ds4_gpu_tensor_view(t,(uint64_t)(rows-1)*width*4,(uint64_t)width*4);
        ok = last && fit_dump(dir,39,"logits",last,0,1,width);
        ds4_gpu_tensor_free(last);
    }
    return ok;
}

static bool fit_capture(ds41_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                        ds41_prefill_row *b, uint32_t layer, uint32_t first, uint32_t count,
                        const int *tokens, uint32_t total) {
    if (getenv("LAB_SCALES") && w->layer[layer].ffn_down_exps->type != DS4_TENSOR_TQ2_5)
        return false;
    const char *dir = getenv("LAB_ACT");
    const unsigned N = DS4_N_EMBD, V = DS4_N_VOCAB, B = 128, K = DS4_N_EXPERT_USED;
    if (dir && !(fit_dump(dir,layer,"split",b->ffn_split,first,count,24) &&
                 (first || fit_dump(dir,layer,"check",b->mid,0,8,N)) &&
                 fit_dump(dir,layer,"norm",b->norm,first,count,N) &&
                 fit_dump(dir,layer,"ids",b->selected,first,count,K) &&
                 fit_dump(dir,layer,"weights",b->route_weights,first,count,K))) return false;
    if (!first) fprintf(stderr,"layer %u t=%.3f\n",layer,now_sec());
    dir = getenv("LAB_OUT");
    if (layer + 1 != DS4_N_LAYER || !dir) return true;
    ds4_gpu_tensor *x=ds4_gpu_tensor_alloc((uint64_t)count*N*4);
    ds4_gpu_tensor *norm=ds4_gpu_tensor_alloc((uint64_t)B*N*4);
    ds4_gpu_tensor *z=ds4_gpu_tensor_alloc((uint64_t)B*V*4);
    bool ok=x && norm && z && ds4_gpu_begin_commands() &&
        ds4_gpu_hc_weighted_sum_split_tensor(x,b->residual,b->ffn_split,N,DS4_N_HC) &&
        ds4_gpu_dsv41_quantize(x,N,count,DS4_V41_BF16) && ds4_gpu_end_commands();
    for (uint32_t off=0;ok && off<count;off+=B) {
        uint32_t rows=count-off < B ? count-off : B;
        ds4_gpu_tensor *block=ds4_gpu_tensor_view(x,(uint64_t)off*N*4,(uint64_t)rows*N*4);
        ok=block && ds4_gpu_begin_commands() && ds41_norm_batch(norm,block,m,w->output_norm,rows) &&
            ds41_output_projection(g,z,m,w,norm,rows) && ds4_gpu_end_commands() &&
            (getenv("LAB_COMPACT") ? fit_compact(dir,z,first+off,rows,V,tokens,total)
                                   : fit_dump(dir,layer,"logits",z,first+off,rows,V));
        ds4_gpu_tensor_free(block);
    }
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(norm);
    ds4_gpu_tensor_free(z);
    return ok;
}
