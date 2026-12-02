#include <math.h>
// S condition only (two independent climbers with kick s), used to probe calibration atoms and L.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static uint64_t st[4];
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint64_t nxt(void){uint64_t r=rotl(st[1]*5,7)*9,t=st[1]<<17;st[2]^=st[0];st[3]^=st[1];st[1]^=st[2];st[0]^=st[3];st[2]^=t;st[3]=rotl(st[3],45);return r;}
static double U(void){return (nxt()>>11)*0x1.0p-53;}
static int RI(int n){return (int)(U()*n);}
static void seed(uint64_t s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;uint64_t z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;st[i]=z^(z>>31);}}
int N,K; float *F;
void make(void){
  size_t M=1ULL<<N; double *tab=malloc(sizeof(double)*N*(1<<(K+1))); int pos[64][32];
  for(int i=0;i<N*(1<<(K+1));i++) tab[i]=U();
  for(int i=0;i<N;i++){pos[i][0]=i;int others[64],no=0;for(int j=0;j<N;j++)if(j!=i)others[no++]=j;
    for(int j=0;j<K;j++){int r=j+RI(no-j);int t=others[j];others[j]=others[r];others[r]=t;pos[i][j+1]=others[j];}}
  double mn=1e9,mx=-1e9; double *G=malloc(sizeof(double)*M);
  for(size_t g=0;g<M;g++){double f=0;for(int i=0;i<N;i++){int sub=0;for(int j=0;j<=K;j++)sub|=((g>>pos[i][j])&1)<<j;f+=tab[i*(1<<(K+1))+sub];}G[g]=f;if(f<mn)mn=f;if(f>mx)mx=f;}
  for(size_t g=0;g<M;g++)F[g]=(float)((G[g]-mn)/(mx-mn));
  free(G);free(tab);
}
typedef struct{uint32_t g; double h,best; int perm[64],pp,pending; long climbstart; int first;} Ag;
long nclimb_first=0,len_first=0,nclimb_post=0,len_post=0;
void init(Ag*a){a->g=(uint32_t)(nxt()&((1ULL<<N)-1));a->pending=1;a->best=-1;a->pp=N;a->first=1;a->climbstart=0;}
void shuffle(Ag*a){for(int i=0;i<N;i++)a->perm[i]=i;for(int i=N-1;i>0;i--){int r=RI(i+1);int t=a->perm[i];a->perm[i]=a->perm[r];a->perm[r]=t;}a->pp=0;}
void step(Ag*a,int s,long *ev){
  if(a->pending){a->h=F[a->g];(*ev)++;if(a->h>a->best)a->best=a->h;a->pending=0;shuffle(a);return;}
  int b=a->perm[a->pp++]; uint32_t q=a->g^(1u<<b); double hq=F[q];(*ev)++;
  if(hq>a->h){a->g=q;a->h=hq;if(hq>a->best)a->best=hq;shuffle(a);}
  if(a->pp>=N){ // at peak: record climb length, kick
    long L=*ev - a->climbstart; if(a->first){nclimb_first++;len_first+=L;a->first=0;}else{nclimb_post++;len_post+=L;}
    int idx[64];for(int i=0;i<N;i++)idx[i]=i;for(int i=0;i<s;i++){int r=i+RI(N-i);int t=idx[i];idx[i]=idx[r];idx[r]=t;a->g^=(1u<<idx[i]);}
    a->pending=1;a->climbstart=*ev;}
}
int cmp(const void*x,const void*y){double a=*(double*)x,b=*(double*)y;return (a>b)-(a<b);}
int main(int argc,char**argv){
  N=atoi(argv[1]);K=atoi(argv[2]);int B=atoi(argv[3]);int nl=atoi(argv[4]),np=atoi(argv[5]);int s=3;
  F=malloc(sizeof(float)*(1ULL<<N));
  // phase: calibration landscapes then eval landscapes
  double *bestB=malloc(sizeof(double)*nl*np*2);
  for(int ph=0;ph<2;ph++){
    for(int l=0;l<nl;l++){seed(1000003ULL*(ph+1)+l*7919+N*131+K+ (uint64_t)atoi(argv[6])*99991ULL);make();
      for(int p=0;p<np;p++){Ag a[2];init(&a[0]);init(&a[1]);long ev0=0,ev1=0;
        while(ev0+ev1<B){ if(U()<0.5){step(&a[0],s,&ev0);step(&a[1],s,&ev1);}else{step(&a[1],s,&ev1);step(&a[0],s,&ev0);} }
        double b=a[0].best>a[1].best?a[0].best:a[1].best; bestB[(ph*nl+l)*np+p]=b;}}
  }
  int n=nl*np; double *c=malloc(sizeof(double)*n);memcpy(c,bestB,sizeof(double)*n);qsort(c,n,sizeof(double),cmp);
  double hstar=c[n/2]; // upper median
  double hstar_lo=c[n/2-1];
  int ge_cal=0,glob_cal=0,ge_ev=0,glob_ev=0;
  for(int i=0;i<n;i++){if(bestB[i]>=hstar)ge_cal++;if(bestB[i]>=1.0f)glob_cal++;if(bestB[n+i]>=hstar)ge_ev++;if(bestB[n+i]>=1.0f)glob_ev++;}
  // per-landscape spread of success on eval
  double mnp=1,mxp=0,sp=0,sp2=0; for(int l=0;l<nl;l++){int k=0;for(int p=0;p<np;p++)if(bestB[n+l*np+p]>=hstar)k++;double q=(double)k/np;sp+=q;sp2+=q*q;if(q<mnp)mnp=q;if(q>mxp)mxp=q;}
  // number of distinct values among top half (atoms)
  double sdl=sqrt(sp2/nl-(sp/nl)*(sp/nl)); printf("between-landscape SD of p_l=%.3f ",sdl);
  int distinct=1; for(int i=n/2+1;i<n;i++) if(c[i]!=c[i-1]) distinct++;
  printf("N=%d K=%d B=%d h*=%.4f (lower median %.4f) P_S(>=h*) calib=%.3f eval=%.3f  P(global) calib=%.3f eval=%.3f  per-landscape P range eval [%.2f,%.2f] distinct top-half values=%d  L_first=%.1f L_post=%.1f\n",
    N,K,B,hstar,hstar_lo,(double)ge_cal/n,(double)ge_ev/n,(double)glob_cal/n,(double)glob_ev/n,mnp,mxp,distinct,(double)len_first/nclimb_first,(double)len_post/nclimb_post);
}
