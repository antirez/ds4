
static int schedule623(const int32_t *ids,uint32_t n,const int32_t *miss,int nm,
                       uint32_t *hits,uint32_t *cold,uint32_t *nh,uint32_t *nc,
                       uint64_t *adj,uint64_t *hist){
    uint32_t count[384]={0};
    uint64_t absent[6]={0};
    for(int j=0;j<nm;j++){
        unsigned e=(unsigned)miss[j];
        if(e>=384u)return 0;
        absent[e>>6]|=(uint64_t)1<<(e&63);
    }
    for(uint32_t p=0;p<n;p++){
        int32_t e=ids[p];
        if(e<0)continue;
        if(e>=384)return 0;
        count[e]++;
    }
    uint32_t a=0,b=0;
    for(unsigned e=0;e<384;e++){
        const uint32_t length=count[e];
        if(!length)continue;
        *adj+=length-1;
        hist[length<17?length:17]++;
        if((absent[e>>6]>>(e&63))&1){
            count[e]=0x80000000u|b;
            b+=length;
        }else{
            count[e]=a;
            a+=length;
        }
    }
    for(uint32_t p=0;p<n;p++){
        const int32_t e=ids[p];
        if(e<0)continue;
        const uint32_t slot=count[e]++;
        (slot>>31?cold:hits)[slot&0x7fffffffu]=p;
    }
    *nh=a;*nc=b;return 1;
}
