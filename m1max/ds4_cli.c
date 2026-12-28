
#include "ds4_help.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>

void ds4_gpu_behind_deep(int);
extern int ds4_read_exact;
static ds4_engine_options opt={.model_path="ds4flash.gguf",.backend=DS4_BACKEND_METAL,.mtp_draft_tokens=1,.mtp_margin=3.f};
static ds4_engine *engine;
static ds4_session *session;
static ds4_tokens ids;
static ds4_sampling sampling={.6f,0,DS4_DEFAULT_TOP_P,DS4_DEFAULT_MIN_P};
static uint64_t rng;
static int tokens[DS4_DECODE_CAP],limit=50000,room=DS4_PACK_CONTEXT;
static char why[256],*input;
static const char *system_text,*prompt;
static ds4_think_mode think=DS4_THINK_NONE;
static bool raw,dump,seeded;

static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int usage(int rc){
    fputs("ds4 -p 'question' | ds4 --prompt-file PATH | command | ds4\n"
          "  -m PACK   -c CONTEXT   -n MAX_TOKENS   --system TEXT\n"
          "  --think [0-100]  --nothink  --temp T  --top-p P  --min-p P  --seed N\n"
          "  --raw (plain tokens)   --dump-tokens (JSON)\n",rc?stderr:stdout);
    return rc;
}
static const char *read_all(const char *path){
    FILE *f=strcmp(path,"-")?fopen(path,"rb"):stdin;
    if(!f){perror(path);exit(1);}
    size_t n=0,cap=65536;
    input=malloc(cap);
    while(input){
        n+=fread(input+n,1,cap-n-1,f);
        if(ferror(f)){perror(path);exit(1);}
        if(feof(f))break;
        cap*=2;input=realloc(input,cap);
    }
    if(!input){perror("prompt");exit(1);}
    if(f!=stdin)fclose(f);
    input[n]=0;return input;
}
static void render(const char *given) {
    if(given){
        char *end;
        for(const char *s=read_all(given);;s=end){
            long v=strtol(s,&end,10);if(s==end)break;
            ds4_tokens_push(&ids,(int)v);
        }
    }else if(raw)ds4_tokenize_text(engine,prompt,&ids);
    else if(!strncmp(prompt,"<｜begin▁of▁sentence｜>",sizeof "<｜begin▁of▁sentence｜>"-1))
        ds4_tokenize_rendered_chat(engine,prompt,&ids);
    else{
        ds4_chat_begin(engine,&ids);
        const char *effort=ds4_deepseek41_reasoning_effort_text(think);
        if(effort)ds4_chat_append_message(engine,&ids,"system",effort);
        if(system_text&&*system_text)ds4_chat_append_message(engine,&ids,"system",system_text);
        ds4_chat_append_message(engine,&ids,"user",prompt);
        ds4_chat_append_assistant_prefix(engine,&ids,think);
    }
}
static int answer(void){
    if(dump){
        putchar('[');
        for(int i=0;i<ids.len;i++)printf("%s%d",i?",":"",ids.v[i]);
        puts("]");return 0;
    }
    if(!ids.len || ids.len>=room){fprintf(stderr,"ds4: %d prompt tokens for context %d\n",ids.len,room);return 1;}
    if(ds4_session_create(&session,engine,room))return 1;
    const bool replay=getenv("LLMS_DS4_FORCE_IDS")!=NULL;
    const char *through=getenv("LLMS_DS4_FORCE_THROUGH_STOP");
    const bool carry=replay&&through&&atoi(through);
    if(!replay)ds4_repetition_any(session);
    double start=now();
    const char *exact=getenv("LLMS_DS4_READ_EXACT");
    ds4_read_exact=exact&&atoi(exact)>1;
    int rc=ds4_session_sync(session,&ids,why,sizeof why);
    ds4_read_exact=0;
    if(rc)return 1;
    const double began=now();
    bool thinking=!replay&&ds4_think_mode_enabled(think),over=false;
    const int eos=ds4_token_eos(engine),close=ds4_token_think_end(engine);
    const int space=ds4_session_ctx(session)-ds4_session_pos(session)-1;
    if(limit>space)limit=space;
    int made=0;
    while(!over&&made<limit){
        if(!replay)ds4_session_end_token(thinking?close:eos);
        ds4_sampling p=thinking?(ds4_sampling){1.f,0,1.f,.1f}:sampling;
        int id=ds4_decode_pick(session,p,&rng);
        if(id<0)return 1;
        if(!carry&&ds4_token_is_stop_for_think_mode(engine,id,think))break;
        if(!replay){ds4_session_set_route_class(session,1);ds4_gpu_behind_deep(thinking);}
        int n=replay?ds4_session_eval_speculative(session,id,limit-made,carry?-1:eos,
            p.temperature,p.top_k,p.top_p,p.min_p,&rng,tokens,DS4_DECODE_CAP,why,sizeof why):
            ds4_decode_block(session,id,limit-made,p,&rng,tokens,why,sizeof why);
        if(n<1)return 1;
        for(int j=0;j<n&&made<limit;j++){
            int v=tokens[j];
            if(!carry&&ds4_token_is_stop_for_think_mode(engine,v,think)){over=true;break;}
            if(!replay)ds4_session_dry_feed(v,thinking);
            made++;
            if(thinking){if(v==close)thinking=false;continue;}
            size_t len;char *piece=ds4_token_text(engine,v,&len);
            if(len)fwrite(piece,1,len,stdout);
            free(piece);
        }
        fflush(stdout);
    }
    ds4_session_end_token(-1);
    double end=now();
    if(!replay)putchar('\n');
    fprintf(stderr,"ds4: prefill: %.2f t/s, generation: %.2f t/s\n",ids.len/(began-start),made/(end-began));
    return 0;
}
int main(int argc,char **argv){
    const char *given=getenv("LLMS_DS4_PROMPT_IDS");
    const char *file=NULL;
    for(int i=1;i<argc;i++){
        const char *k=argv[i];
        if(!strcmp(k,"-h")||!strcmp(k,"--help"))return usage(0);
        if(!strcmp(k,"--dump-tokens")){dump=true;continue;}
        if(!strcmp(k,"--raw")||!strcmp(k,"--raw-prompt")){raw=true;continue;}
        if(!strcmp(k,"--nothink")){think=DS4_THINK_NONE;continue;}
        if(!strcmp(k,"--think")){
            think=DS4_THINK_HIGH;
            if(i+1<argc&&argv[i+1][0]!='-'&&!ds4_think_mode_parse_level(argv[++i],&think))return usage(2);
            continue;
        }
        if(++i>=argc)return usage(2);
        const char *v=argv[i];
        if(!strcmp(k,"-p")||!strcmp(k,"--prompt"))prompt=v;
        else if(!strcmp(k,"--prompt-file"))file=v;
        else if(!strcmp(k,"-m")||!strcmp(k,"--model"))opt.model_path=v;
        else if(!strcmp(k,"-sys")||!strcmp(k,"--system"))system_text=v;
        else if(!strcmp(k,"-n")||!strcmp(k,"--tokens"))limit=atoi(v);
        else if(!strcmp(k,"-c")||!strcmp(k,"--ctx"))room=atoi(v);
        else if(!strcmp(k,"--temp")||!strcmp(k,"--temperature"))sampling.temperature=strtof(v,NULL);
        else if(!strcmp(k,"--top-p"))sampling.top_p=strtof(v,NULL);
        else if(!strcmp(k,"--min-p"))sampling.min_p=strtof(v,NULL);
        else if(!strcmp(k,"--seed"))rng=strtoull(v,NULL,10),seeded=true;
        else return usage(2);
    }
    if(room<2||limit<0||(prompt&&file))return usage(2);
    if(!prompt&&!given){
        if(!file&&isatty(0))return usage(2);
        prompt=read_all(file?file:"-");
    }
    if(!seeded)rng=(uint64_t)time(NULL)^((uint64_t)getpid()<<32);
    if(!ds4_apply_pack(&opt)){fprintf(stderr,"ds4: cannot find the 1214 pack at %s\n",opt.model_path);return 1;}
    opt.context_size=opt.placement_ctx_hint=room;
    llms_adopted_engine_defaults(&opt);
    if(ds4_engine_open(&engine,&opt))return 1;
    render(given);
    int rc=answer();
    if(rc&&*why)fprintf(stderr,"ds4: %s\n",why);
    if(session)ds4_session_free(session);
    ds4_tokens_free(&ids);ds4_engine_close(engine);free(input);
    return rc;
}
