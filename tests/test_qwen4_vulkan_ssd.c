/* Real-model parity across resident and SSD execution, plus checkpoint replay.
 * Runs models sequentially to keep a 64 GB desktop responsive. */
#include "ds4.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc!=2) { fprintf(stderr,"usage: %s QWEN_GGUF\n",argv[0]); return 2; }
    float *reference=NULL,*logits=NULL;
    int vocab=0,chosen[3];
    for (int streaming=0;streaming<=1;streaming++) {
        ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_VULKAN,
            .power_percent=90,.context_size=256,.prefill_chunk=32,
            .ssd_streaming=streaming,.ssd_streaming_cache_bytes=2ull<<30};
        ds4_engine *engine=NULL; ds4_session *session=NULL;
        assert(ds4_engine_open(&engine,&opt)==0);
        if (!streaming) {
            vocab=ds4_engine_vocab_size(engine);
            reference=malloc((size_t)3*vocab*sizeof(float)); logits=malloc((size_t)vocab*sizeof(float));
            assert(reference && logits);
        }
        ds4_tokens prompt={0}; char error[256]={0};
        ds4_encode_chat_prompt(engine,NULL,"Count from one to ten.",DS4_THINK_NONE,&prompt);
        assert(ds4_session_create(&session,engine,256)==0);
        assert(ds4_session_sync(session,&prompt,error,sizeof(error))==0);
        ds4_session_snapshot snapshot={0};
        for (int step=0;step<3;step++) {
            assert(ds4_session_copy_logits(session,logits,vocab)==vocab);
            if (!streaming) { memcpy(reference+(size_t)step*vocab,logits,(size_t)vocab*4); chosen[step]=ds4_session_argmax(session); }
            else {
                double maximum=0,mean=0;
                for (int j=0;j<vocab;j++) {
                    double d=fabs(logits[j]-reference[(size_t)step*vocab+j]);
                    assert(isfinite(logits[j])); if(d>maximum) maximum=d; mean+=d;
                }
                printf("SSD/resident step %d: max logits difference %.8g, mean %.8g, argmax %d/%d\n",
                    step,maximum,mean/vocab,ds4_session_argmax(session),chosen[step]); fflush(stdout);
                assert(maximum<0.002 && ds4_session_argmax(session)==chosen[step]);
            }
            if (step<2) assert(ds4_session_eval(session,chosen[step],error,sizeof(error))==0);
        }
        if (streaming) {
            assert(ds4_session_save_snapshot(session,&snapshot,error,sizeof(error))==0);
            assert(ds4_session_eval(session,chosen[2],error,sizeof(error))==0);
            assert(ds4_session_copy_logits(session,reference,vocab)==vocab);
            assert(ds4_session_load_snapshot(session,&snapshot,error,sizeof(error))==0);
            assert(ds4_session_eval(session,chosen[2],error,sizeof(error))==0);
            assert(ds4_session_copy_logits(session,logits,vocab)==vocab);
            assert(!memcmp(logits,reference,(size_t)vocab*4));
            ds4_session_snapshot_free(&snapshot);
        }
        ds4_tokens_free(&prompt); ds4_session_free(session); ds4_engine_close(engine);
    }
    free(reference); free(logits);
    puts("Qwen Vulkan resident/SSD parity and exact snapshot continuation passed");
    return 0;
}
