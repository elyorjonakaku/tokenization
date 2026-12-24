/* Greedy pair-merge vocabulary learner (BPE or WordPiece score).
   Usage: merge_trainer counts.tsv n_merges mode(bpe|wp) min_pair_count > merges.tsv
   counts.tsv: word<TAB>count (UTF-8). Output: one merge per line "left<TAB>right".
   BPE score  = c(ab)
   WP  score  = exact gain in corpus log-likelihood of a unigram model over units when a,b are merged
                (likelihood criterion of Schuster & Nakajima 2012). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define MAXSYM 400000
typedef struct {int *s; int n; long long c;} Word;
static char *sym[MAXSYM]; static int nsym=0; static long long freq[MAXSYM];
/* symbol table */
#define SH (1<<20)
static int sht[SH];
static unsigned long hs(const char*s){unsigned long h=1469598103934665603UL;while(*s){h^=(unsigned char)*s++;h*=1099511628211UL;}return h;}
static int symid(const char*s){unsigned long h=hs(s)&(SH-1);while(sht[h]>=0){if(!strcmp(sym[sht[h]],s))return sht[h];h=(h+1)&(SH-1);}sym[nsym]=strdup(s);sht[h]=nsym;return nsym++;}
/* pair table */
#define PH (1<<22)
typedef struct {long long key; long long c; int *w; int nw, cap, in;} Pair;
static Pair *pt; static int *used; static int nused=0; static long long NTOT=0;
static double xl(double x){return x>0?x*log(x):0;}
static long long pk(int a,int b){return ((long long)a<<32)|(unsigned)b;}
static Pair* pget(int a,int b,int create){long long k=pk(a,b);unsigned long h=((unsigned long)k*11400714819323198485UL)>>42;
  while(pt[h].key!=-1){if(pt[h].key==k){ if(create&&!pt[h].in){pt[h].in=1;used[nused++]=h;} return &pt[h];} h=(h+1)&(PH-1);} if(!create)return NULL; pt[h].key=k; pt[h].in=1; used[nused++]=h; return &pt[h];}
static void padd(int a,int b,long long c,int wi){Pair*p=pget(a,b,1);p->c+=c; if(c>0){ if(p->nw==p->cap){p->cap=p->cap?p->cap*2:4;p->w=realloc(p->w,p->cap*sizeof(int));} p->w[p->nw++]=wi;}}
int main(int argc,char**argv){
  memset(sht,-1,sizeof(sht)); pt=calloc(PH,sizeof(Pair)); used=malloc(PH*sizeof(int)); for(long i=0;i<PH;i++)pt[i].key=-1;
  FILE*f=fopen(argv[1],"r"); int M=atoi(argv[2]); int wp=!strcmp(argv[3],"wp"); long long minc=atoll(argv[4]);
  int nw=0,capw=1024; Word*W=malloc(capw*sizeof(Word)); char line[4096];
  while(fgets(line,sizeof line,f)){char*t=strchr(line,'\t'); if(!t)continue; *t=0; long long c=atoll(t+1);
    int L=strlen(line); int *s=malloc((L+1)*sizeof(int)); int n=0; char ch[8];
    for(int i=0;i<L;){int k=1;unsigned char u=line[i]; if(u>=0xF0)k=4; else if(u>=0xE0)k=3; else if(u>=0xC0)k=2;
      memcpy(ch,line+i,k);ch[k]=0;int id=symid(ch);s[n++]=id;freq[id]+=c;NTOT+=c;i+=k;}
    if(nw==capw){capw*=2;W=realloc(W,capw*sizeof(Word));} W[nw].s=s;W[nw].n=n;W[nw].c=c;nw++;}
  for(int i=0;i<nw;i++)for(int j=0;j+1<W[i].n;j++)padd(W[i].s[j],W[i].s[j+1],W[i].c,i);
  for(int m=0;m<M;m++){
    Pair*best=NULL; double bs=-1;
    int nu2=0;
    for(int q=0;q<nused;q++){Pair*p=&pt[used[q]]; if(p->c<=0){p->in=0;continue;} used[nu2++]=used[q]; if(p->c<minc)continue;
      int a=p->key>>32,b=(int)(p->key&0xffffffff); double sc; double c=p->c;
      if(!wp) sc=c; else if(a!=b) sc=xl(freq[a]-c)-xl(freq[a])+xl(freq[b]-c)-xl(freq[b])+xl(c)-(xl(NTOT-c)-xl(NTOT));
      else sc=xl(freq[a]-2*c)-xl(freq[a])+xl(c)-(xl(NTOT-c)-xl(NTOT));
      if(sc>bs*(1+1e-12) || (sc>=bs*(1-1e-12) && best && (p->c>best->c || (p->c==best->c && p->key<best->key)))){bs=sc;best=p;}}
    nused=nu2;
    if(!best)break;
    int a=best->key>>32,b=(int)(best->key&0xffffffff);
    char buf[2048]; snprintf(buf,sizeof buf,"%s%s",sym[a],sym[b]); int z=symid(buf);
    printf("%s\t%s\n",sym[a],sym[b]);
    int *ws=best->w; int nws=best->nw; best->w=NULL; best->nw=best->cap=0;
    for(int q=0;q<nws;q++){int i=ws[q]; if(q&&ws[q-1]==i)continue; Word*w=&W[i]; int has=0;
      for(int j=0;j+1<w->n;j++)if(w->s[j]==a&&w->s[j+1]==b){has=1;break;} if(!has)continue;
      for(int j=0;j+1<w->n;j++)padd(w->s[j],w->s[j+1],-w->c,i);
      int n2=0; for(int j=0;j<w->n;){ if(j+1<w->n&&w->s[j]==a&&w->s[j+1]==b){w->s[n2++]=z;freq[a]-=w->c;freq[b]-=w->c;freq[z]+=w->c;NTOT-=w->c;j+=2;} else w->s[n2++]=w->s[j++];}
      w->n=n2; for(int j=0;j+1<w->n;j++)padd(w->s[j],w->s[j+1],w->c,i);}
    free(ws);
  }
  return 0;}
