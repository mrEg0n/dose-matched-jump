#include <stdint.h>
#include <stdlib.h>
#include <string.h>
enum{S=0,SP=1,AO=2,CM=3,VM=4,TP=5,SOLO=6};
typedef struct{uint64_t s[4];}R;
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(R*r){uint64_t*s=r->s;uint64_t o=rl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return o;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void sd(R*r,uint64_t v){for(int i=0;i<4;i++)r->s[i]=sm(&v);}
static inline uint32_t rb(R*r,uint32_t n){return (uint32_t)(((nx(r)>>32)*n)>>32);}

void gen_F(int n,int k,const double*tb,const int*ps,double*F){
  size_t M=(size_t)1<<n,tw=(size_t)1<<(k+1);int lo=n/2,hi=n-lo;
  uint32_t*L=malloc(sizeof(uint32_t)<<lo),*H=malloc(sizeof(uint32_t)<<hi);
  memset(F,0,M*sizeof(double));
  for(int i=0;i<n;i++){const int*p=ps+i*(k+1);const double*t=tb+i*tw;
    for(uint32_t g=0;g<(1u<<lo);g++){uint32_t u=0;for(int j=0;j<=k;j++)if(p[j]<lo)u|=((g>>p[j])&1u)<<j;L[g]=u;}
    for(uint32_t g=0;g<(1u<<hi);g++){uint32_t u=0;for(int j=0;j<=k;j++)if(p[j]>=lo)u|=((g>>(p[j]-lo))&1u)<<j;H[g]=u;}
    uint32_t mk=(1u<<lo)-1;
    for(size_t g=0;g<M;g++)F[g]+=t[L[g&mk]|H[g>>lo]];}
  double mn=F[0];for(size_t g=1;g<M;g++)if(F[g]<mn)mn=F[g];
  double mx=-1;for(size_t g=0;g<M;g++){F[g]-=mn;if(F[g]>mx)mx=F[g];}
  for(size_t g=0;g<M;g++)F[g]/=mx;
  free(L);free(H);}

typedef struct{uint32_t x,bx,src;double h,bh,rec;uint8_t o[32];int pos,pend,stop,role,msg;}Ag;
typedef struct{const double*F;int n,cond,m,s,T,nostop;R r;long ev,turn;double best;int nth;const double*th;
  int*he,*ht;int ncp,cpi;const int*cp;double*ba;int first;int*dose;int nd,kd,dmax;
  long peaks,chg,inter;double ph;}C;

static inline double ev(C*c,uint32_t x){double v=c->F[x];c->ev++;
  if(v>c->best){c->best=v;for(int j=0;j<c->nth;j++)if(c->he[j]<0&&v>=c->th[j]-1e-12){c->he[j]=(int)c->ev;c->ht[j]=(int)c->turn;}}
  while(c->cpi<c->ncp&&c->ev>=c->cp[c->cpi])c->ba[c->cpi++]=c->best;
  return v;}
static inline void flip(C*c,uint32_t*x,int d){uint8_t t[32];for(int i=0;i<c->n;i++)t[i]=i;
  for(int i=0;i<d;i++){int j=i+rb(&c->r,c->n-i);uint8_t q=t[i];t[i]=t[j];t[j]=q;*x^=1u<<t[i];}}
static inline void kick(C*c,Ag*a){flip(c,&a->x,c->s);a->pend=1;a->pos=0;a->stop=0;}
static int copyax(C*c,uint32_t*x,uint32_t src,int m);
static void peak(C*c,Ag*a){c->peaks++;c->ph+=a->h;
  if(c->nostop==2&&a->msg&&a->role==2){a->msg=0;int d=copyax(c,&a->x,a->src,c->cond==TP?c->n:c->m);if(d>0){c->chg++;a->pend=1;a->pos=0;if(c->cond==TP)kick(c,a);return;}}
  if(c->cond==S){kick(c,a);return;}
  if(c->cond==SP){if(a->h>a->bh){a->bh=a->h;a->bx=a->x;}else{a->x=a->bx;a->h=a->bh;}kick(c,a);return;}
  if(c->nostop==1){kick(c,a);return;}
  if(!c->first||a->role==1){a->stop=1;return;}
  if(a->h<a->rec)kick(c,a);else a->stop=1;}
static inline void step(C*c,Ag*a){if(a->stop)return;
  if(a->pend){a->h=ev(c,a->x);a->pend=0;a->pos=0;return;}
  int j=a->pos+rb(&c->r,c->n-a->pos);uint8_t q=a->o[a->pos];a->o[a->pos]=a->o[j];a->o[j]=q;
  uint32_t y=a->x^(1u<<a->o[a->pos]);double v=ev(c,y);
  if(v>a->h){a->x=y;a->h=v;a->pos=0;}else{a->pos++;if(a->pos==c->n)peak(c,a);}}
static int copyax(C*c,uint32_t*x,uint32_t src,int m){uint8_t t[32];int d=0;for(int i=0;i<c->n;i++)t[i]=i;
  for(int i=0;i<m;i++){int j=i+rb(&c->r,c->n-i);uint8_t q=t[i];t[i]=t[j];t[j]=q;uint32_t b=1u<<t[i];if((*x^src)&b){*x^=b;d++;}}return d;}
static void exch(C*c,Ag*a){
  for(int i=0;i<2;i++)if(a[i].pend){a[i].h=ev(c,a[i].x);a[i].pend=0;a[i].pos=0;}
  int w=a[0].h>a[1].h?0:(a[1].h>a[0].h?1:(int)rb(&c->r,2));Ag*A=&a[w],*B=&a[1-w];
  c->first=1;A->role=1;B->role=2;B->rec=A->h;A->msg=0;int was=B->stop;B->stop=0;int d=0;
  if(c->nostop==2&&(c->cond==CM||c->cond==TP)&&!was){B->msg=1;B->src=A->x;c->kd++;return;}
  if(c->cond==CM||c->cond==TP){d=copyax(c,&B->x,A->x,c->cond==TP?c->n:c->m);if(c->cond==CM&&c->dose&&c->kd<c->dmax)c->dose[c->kd]=d;c->kd++;}
  else if(c->cond==VM){d=c->nd>0?c->dose[c->kd%c->nd]:0;c->kd++;if(d>0)flip(c,&B->x,d);}
  if(d>0){c->chg++;if(!was)c->inter++;B->pend=1;B->pos=0;if(c->cond==TP&&A->stop)kick(c,B);}
  else if(was)kick(c,B);}
static void init(C*c,Ag*a,uint32_t x){memset(a,0,sizeof(Ag));a->x=x;a->bx=x;a->h=-1;a->bh=-1;a->pend=1;for(int i=0;i<c->n;i++)a->o[i]=i;}

/* diag: 0 evals,1 turns,2 peaks,3 sum peak h,4 messages that changed something,5 of which reached a climbing agent,
   6 mean distance sampled every 37 turns,7 fraction of turns at same point,8 exchanges */
void run_batch(const double*F,int n,int cond,int m,int s,int T,int nostop,long cap,long capT,uint64_t seed,int np,
  int nth,const double*th,int*he,int*ht,int ncp,const int*cp,double*ba,double*dg,int*dose,int*nds,int dmax){
  for(int p=0;p<np;p++){C c;memset(&c,0,sizeof c);c.F=F;c.n=n;c.cond=cond;c.m=m;c.s=s;c.T=T;c.nostop=nostop;c.best=-1;
    c.nth=nth;c.th=th;c.he=he+p*nth;c.ht=ht+p*nth;c.ncp=ncp;c.cp=cp;c.ba=ba+p*ncp;c.dmax=dmax;
    for(int j=0;j<nth;j++){c.he[j]=-1;c.ht[j]=-1;}
    for(int j=0;j<ncp;j++)c.ba[j]=-1;
    if(dose){c.dose=dose+(size_t)p*dmax;c.nd=(cond==VM)?nds[p]:0;}
    R st;sd(&st,seed*1000003ULL+p);uint32_t mk=(n==32)?0xffffffffu:((1u<<n)-1);uint32_t x0=(uint32_t)nx(&st)&mk,x1=(uint32_t)nx(&st)&mk;
    sd(&c.r,seed*7919ULL+p*104729ULL+11);
    double ds=0;long dn=0,same=0;
    if(cond==SOLO){Ag a;init(&c,&a,x0);double mh=-1;uint32_t mx=x0;c.first=1;
      for(c.turn=1;c.ev<cap||c.turn<=capT;c.turn++){
        if(c.turn%T==0){if(a.pend){a.h=ev(&c,a.x);a.pend=0;a.pos=0;}
          if(a.h>=mh){mh=a.h;mx=a.x;}else{int d=copyax(&c,&a.x,mx,m>n?n:m);if(d>0){c.chg++;c.inter++;a.pend=1;a.pos=0;if(m>=n)kick(&c,&a);}}}
        if(a.pend){a.h=ev(&c,a.x);a.pend=0;a.pos=0;continue;}
        int j=a.pos+rb(&c.r,n-a.pos);uint8_t q=a.o[a.pos];a.o[a.pos]=a.o[j];a.o[j]=q;
        uint32_t y=a.x^(1u<<a.o[a.pos]);double v=ev(&c,y);
        if(v>a.h){a.x=y;a.h=v;a.pos=0;}else if(++a.pos==n){c.peaks++;c.ph+=a.h;if(a.h>=mh){mh=a.h;mx=a.x;}kick(&c,&a);}}
    } else {Ag a[2];init(&c,&a[0],x0);init(&c,&a[1],x1);int comm=(cond>=AO&&cond<=TP);
      for(c.turn=1;c.ev<cap||c.turn<=capT;c.turn++){
        if(comm&&c.turn%T==0)exch(&c,a);
        int f=(int)rb(&c.r,2);step(&c,&a[f]);step(&c,&a[1-f]);
        if(a[0].x==a[1].x)same++;
        if(c.turn%37==0&&c.turn<=capT){ds+=__builtin_popcount(a[0].x^a[1].x);dn++;}
        if(c.turn>40*(cap+capT))break;}
    }
    double*g=dg+p*9;g[0]=c.ev;g[1]=c.turn;g[2]=c.peaks;g[3]=c.ph;g[4]=c.chg;g[5]=c.inter;g[6]=dn?ds/dn/n:0;g[7]=c.turn?(double)same/c.turn:0;g[8]=c.kd;
    if(nds&&cond==CM)nds[p]=c.kd<dmax?c.kd:dmax;
  }}
