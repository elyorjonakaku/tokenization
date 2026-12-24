"""MODULES 4,6,7,8 - statistics, tables and 300-DPI figures from outputs/raw/*.csv.
Usage: python 03_analysis.py OUT_DIR"""
import sys,glob,os,itertools,math,json,platform
import numpy as np,pandas as pd
from scipy import stats
import statsmodels.formula.api as smf, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image, ImageOps
OUT=sys.argv[1]; FIG=f'{OUT}/figures'; TAB=f'{OUT}/tables'; os.makedirs(FIG,exist_ok=True); os.makedirs(TAB,exist_ok=True)
d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/raw/raw_*.csv'))],ignore_index=True)
LN={'en':'English','es':'Spanish','cs':'Czech','ru':'Russian','fi':'Finnish','tr':'Turkish'}; LO=list(LN)
ALG={'BPE':'BPE','WP':'WordPiece','UNI':'Unigram'}; AO=['BPE','WP','UNI']
COL={'BPE':'#257de0','WP':'#f47230','UNI':'#00b894'}; MK={'BPE':'o','WP':'s','UNI':'^'}; LS={'BPE':'-','WP':'--','UNI':':'}
plt.rcParams.update({'savefig.dpi':300,'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':9,
  'axes.edgecolor':'#94a3b8','axes.linewidth':0.8,'axes.grid':True,'grid.color':'#e5e7eb','grid.linewidth':0.6,
  'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':2,'lines.markersize':6})
def save(fig,name):
    p=f'{FIG}/{name}.png'; fig.savefig(p,dpi=300,bbox_inches='tight',facecolor='white'); plt.close(fig)
    with Image.open(p) as im: fr=ImageOps.expand(im.convert('RGB'),border=1,fill='#94a3b8')
    fr.save(p,dpi=(300,300))
J=10; RATIO=1/9
def crt(a,b):
    """Nadeau-Bengio corrected resampled t-test on paired fold scores."""
    x=np.asarray(a)-np.asarray(b); m=x.mean(); v=x.var(ddof=1)
    if v==0: return m,0.0,1.0
    t=m/math.sqrt((1/J+RATIO)*v); return m,t,2*stats.t.sf(abs(t),J-1)
d.loc[d.n_gold==0,['bP','bR','bF1']]=np.nan   # Turkish: no gold segmentation available
nat=d[d.native==1].copy(); nat['alg']=nat.vocab
summ={}
# ---------- Table: corpus
cs=pd.read_csv(f'{OUT}/corpus_stats.tsv',sep='\t',header=None)
cs=cs[[0,2,4,6,8,10,11,13,15]]; cs.columns=['lang','sentences','tokens','types','hapax','chars','meanlen','gold','stem']
cs['meanlen']=cs.meanlen.str.replace('meanlen ','').astype(float)
g=d.groupby('lang')[['n_gold','n_stem']].mean().round(0)
cs['gold_per_fold']=cs.lang.map(g.n_gold); cs['stem_per_fold']=cs.lang.map(g.n_stem)
cs['lang']=cs.lang.map(LN); cs.to_csv(f'{TAB}/table1_corpora.csv',index=False)
# ---------- Table: native tokenisers mean±SD
MET=['fertility','renyi','single','bF1','stem_rec','bpc','enc_us_per_word','vsize']
agg=nat.groupby(['lang','V','alg'])[MET].agg(['mean','std'])
agg.to_csv(f'{TAB}/native_mean_sd.csv')
# ---------- pairwise corrected t-tests with Holm
rows=[]
for met in ['fertility','renyi','bF1','stem_rec','bpc']:
    for (lg,V),g in nat.groupby(['lang','V']):
        piv=g.pivot(index='fold',columns='alg',values=met)
        if piv.isna().all().all(): continue
        for a,b in [('BPE','WP'),('BPE','UNI'),('WP','UNI')]:
            m,t,p=crt(piv[a],piv[b]); sd=(piv[a]-piv[b]).std(ddof=1)
            rows.append(dict(metric=met,lang=lg,V=V,A=a,B=b,diff=m,t=t,p=p,dz=m/sd if sd>0 else np.nan))
pt=pd.DataFrame(rows)
pt['p_holm']=pt.groupby('metric').p.transform(lambda p:multipletests(p,method='holm')[1])
pt.to_csv(f'{TAB}/pairwise_corrected_t.csv',index=False)
sig=pt.assign(s=pt.p_holm<0.05).groupby(['metric','A','B']).agg(n=('s','size'),n_sig=('s','sum'),
     A_better=('diff',lambda x:0)).reset_index()
# direction-aware counts (higher better except fertility, bpc)
def better(r): 
    lower=r.metric in('fertility','bpc'); return (r['diff']<0) if lower else (r['diff']>0)
pt['A_better']=pt.apply(better,axis=1)
cnt=pt.groupby(['metric','A','B']).apply(lambda g:pd.Series(dict(sig_A=int(((g.p_holm<0.05)&g.A_better).sum()),sig_B=int(((g.p_holm<0.05)&~g.A_better).sum()),ns=int((g.p_holm>=0.05).sum()))),include_groups=False).reset_index()
cnt.to_csv(f'{TAB}/pairwise_counts.csv',index=False)
# ---------- Friedman + Nemenyi over 18 conditions
fr=[]
cond=nat.groupby(['lang','V','alg']).mean(numeric_only=True).reset_index()
for met,lower in [('fertility',1),('renyi',0),('bF1',0),('stem_rec',0),('bpc',1)]:
    piv=cond.pivot_table(index=['lang','V'],columns='alg',values=met)[AO].dropna()
    st,p=stats.friedmanchisquare(*[piv[a] for a in AO])
    rk=(piv if lower else -piv).rank(axis=1).mean()
    N=len(piv); CD=2.343*math.sqrt(3*4/(6*N))
    fr.append(dict(metric=met,chi2=st,p=p,N=N,CD=CD,**{f'rank_{a}':rk[a] for a in AO}))
fr=pd.DataFrame(fr); fr.to_csv(f'{TAB}/friedman_nemenyi.csv',index=False)
# ---------- Factorial vocabulary x inference (fold level, condition as block)
d['cond']=d.lang+'_'+d.V.astype(str)
fac=[]
sub=d[d.infer.isin(['MaxMatch','Viterbi'])]
for met in ['fertility','bF1','stem_rec','bpc']:
    x=sub.dropna(subset=[met]).copy(); x['y']=x[met]-x.groupby('cond')[met].transform('mean')
    mdl=smf.ols('y ~ C(vocab)*C(infer)',data=x).fit(); an=sm.stats.anova_lm(mdl,typ=2)
    ss=an.sum_sq; tot=ss.sum()
    fac.append(dict(metric=met,eta2_vocab=ss['C(vocab)']/tot,eta2_infer=ss['C(infer)']/tot,eta2_inter=ss['C(vocab):C(infer)']/tot,
        p_vocab=an.loc['C(vocab)','PR(>F)'],p_infer=an.loc['C(infer)','PR(>F)'],p_inter=an.loc['C(vocab):C(infer)','PR(>F)']))
fac=pd.DataFrame(fac); fac.to_csv(f'{TAB}/factorial_eta2.csv',index=False)
cellm=d.groupby(['vocab','infer'])[['fertility','bF1','stem_rec','bpc']].mean().reset_index()
# cell differences relative to native, paired by condition
cm=d.groupby(['cond','vocab','infer'])[['bF1','fertility','bpc']].mean().reset_index()
cellsd=[]
for (v,i),g in cm.groupby(['vocab','infer']):
    natinf={'BPE':'Merge','WP':'MaxMatch','UNI':'Viterbi'}[v]
    base=cm[(cm.vocab==v)&(cm.infer==natinf)].set_index('cond')
    gg=g.set_index('cond')
    for met in ['bF1','fertility','bpc']:
        dd=(gg[met]-base[met]).dropna(); w=stats.wilcoxon(dd) if (dd!=0).any() else None
        cellsd.append(dict(vocab=v,infer=i,metric=met,mean=gg[met].mean(),delta=dd.mean(),delta_min=dd.min(),delta_max=dd.max(),p_wilcoxon=w.pvalue if w else np.nan))
cellsd=pd.DataFrame(cellsd); cellsd.to_csv(f'{TAB}/cells_vs_native.csv',index=False)
# ---------- correlation of intrinsic metrics with BPC (condition-centred, 8 cells x 18 conditions)
cm2=d.groupby(['cond','vocab','infer'])[['fertility','renyi','single','bF1','stem_rec','bpc']].mean().reset_index()
for c in ['fertility','renyi','single','bF1','stem_rec','bpc']: cm2[c+'_c']=cm2[c]-cm2.groupby('cond')[c].transform('mean')
cor=[]
for c in ['fertility','renyi','single','bF1','stem_rec']:
    z=cm2[[c+'_c','bpc_c']].dropna(); r,p=stats.spearmanr(z[c+'_c'],z['bpc_c']); cor.append(dict(metric=c,rho=r,p=p,n=len(z)))
cor=pd.DataFrame(cor); cor.to_csv(f'{TAB}/correlation_bpc.csv',index=False)
# ---------- speed (Merge/MaxMatch/Viterbi on same engine)
spd=d.groupby(['infer'])['enc_us_per_word'].agg(['mean','std']).reset_index(); spd.to_csv(f'{TAB}/speed.csv',index=False)
trn=d.groupby(['lang','vocab'])['train_s'].mean().unstack(); trn.to_csv(f'{TAB}/train_time.csv')
# ---------- Final comparison table (averaged over 18 conditions; fold-level SD of condition means)
fin=[]
for (v,i),g in d.groupby(['vocab','infer']):
    pc=g.groupby('cond')[['fertility','renyi','single','bF1','stem_rec','bpc','enc_us_per_word']].mean()
    fin.append(dict(vocab=v,infer=i,native=int(g.native.iloc[0]),**{k:pc[k].mean() for k in pc},**{k+'_sd':pc[k].std() for k in pc}))
fin=pd.DataFrame(fin); fin.to_csv(f'{TAB}/final_comparison.csv',index=False)
# =================== FIGURES
# Fig 2: boundary F1 vs vocabulary size, per language (a)-(f)
fig,axs=plt.subplots(2,3,figsize=(7.2,4.6),sharex=True)
for ax,lg,lab in zip(axs.flat,LO,'abcdef'):
    for a in AO:
        g=nat[(nat.lang==lg)&(nat.alg==a)]
        if lg=='tr': m=g.groupby('V').stem_rec.agg(['mean','std'])
        else: m=g.groupby('V').bF1.agg(['mean','std'])
        ax.errorbar(m.index,m['mean'],yerr=m['std'],color=COL[a],marker=MK[a],ls=LS[a],capsize=2,label=ALG[a])
    ax.set_xscale('log',base=2); ax.set_xticks([4000,8000,16000]); ax.set_xticklabels(['4k','8k','16k'])
    ax.set_title(f'({lab}) {LN[lg]}'+(' — stem recall' if lg=='tr' else ''),fontsize=9,loc='left')
    ax.set_ylabel('Stem-boundary recall' if lg=='tr' else 'Boundary F1')
for ax in axs[1]: ax.set_xlabel('Vocabulary size |V|')
axs[0,0].legend(frameon=False,fontsize=8)
fig.tight_layout(); save(fig,'figure_2_morph_alignment')
# Fig 3: heat map vocab x inference, mean ΔF1 vs native
fig,axs=plt.subplots(1,2,figsize=(7.2,2.6))
INF=['Merge','MaxMatch','Viterbi']
for ax,met,lab,tit in zip(axs,['bF1','fertility'],'ab',['Boundary F1','Fertility (tokens/word)']):
    M=np.full((3,3),np.nan)
    for r in cellmean.itertuples() if False else []: pass
    mm=d[d.lang!='tr'] if met=='bF1' else d
    t=mm.groupby(['vocab','infer'])[met].mean()
    for i,v in enumerate(AO):
        for j,inf in enumerate(INF):
            if (v,inf) in t.index: M[i,j]=t[(v,inf)]
    cmap='Blues' if met=='bF1' else 'Blues_r'
    im=ax.imshow(M,cmap='Blues',aspect='auto')
    for i in range(3):
        for j in range(3):
            if not np.isnan(M[i,j]):
                v=AO[i]; nt={'BPE':'Merge','WP':'MaxMatch','UNI':'Viterbi'}[v]==INF[j]
                ax.text(j,i,f'{M[i,j]:.3f}'+('*' if nt else ''),ha='center',va='center',fontsize=8,
                        color='white' if M[i,j]>np.nanmean(M) else '#191919')
            else: ax.text(j,i,'n/a',ha='center',va='center',fontsize=8,color='#666666')
    ax.set_xticks(range(3)); ax.set_xticklabels(INF); ax.set_yticks(range(3)); ax.set_yticklabels([ALG[a]+' vocab' for a in AO])
    ax.set_title(f'({lab}) {tit}',fontsize=9,loc='left'); ax.grid(False); fig.colorbar(im,ax=ax,fraction=0.046)
fig.tight_layout(); save(fig,'figure_3_vocab_inference')
# Fig 4: fertility vs BPC (condition-centred), all 8 cells
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9))
for ax,c,lab,xl in zip(axs,['fertility','bF1'],'ab',['Fertility (centred)','Boundary F1 (centred)']):
    for a in AO:
        g=cm2[cm2.vocab==a]; ax.scatter(g[c+'_c'],g['bpc_c'],s=22,color=COL[a],marker=MK[a],edgecolors='white',linewidths=0.6,label=ALG[a]+' vocab')
    r=cor.set_index('metric').loc[c,'rho']; ax.set_title(f'({lab}) Spearman ρ = {r:.2f}',fontsize=9,loc='left')
    ax.set_xlabel(xl); ax.set_ylabel('Bits per character (centred)')
axs[0].legend(frameon=False,fontsize=7.5)
fig.tight_layout(); save(fig,'figure_4_intrinsic_vs_bpc')
# Fig 5: mean ranks with Nemenyi CD
fig,ax=plt.subplots(figsize=(7.2,2.4))
mets=list(fr.metric); lbl={'fertility':'Fertility','renyi':'Rényi eff.','bF1':'Boundary F1','stem_rec':'Stem recall','bpc':'BPC'}
w=0.25
for k,a in enumerate(AO):
    ax.bar(np.arange(len(mets))+(k-1)*w,fr[f'rank_{a}'],w-0.02,color=COL[a],label=ALG[a])
ax.axhline(1,color='#94a3b8',lw=0.8)
ax.set_xticks(range(len(mets))); ax.set_xticklabels([lbl[m] for m in mets]); ax.set_ylabel('Mean rank (1 = best)'); ax.set_ylim(0,3.2)
ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(0.5,1.18))
ax.text(len(mets)-0.5,3.05,'Nemenyi CD = '+', '.join(sorted({f'{c:.2f} (N = {n})' for c,n in zip(fr.CD,fr.N)})),ha='right',fontsize=8,color='#666666')
fig.tight_layout(); save(fig,'figure_5_ranks')
open(f'{OUT}/environment.txt','w').write('\n'.join([f'python {platform.python_version()}',platform.platform(),platform.processor() or '',
 *[f'{m} {__import__(m).__version__}' for m in ['numpy','pandas','scipy','statsmodels','matplotlib','tokenizers']]]))
print('rows',len(d),'langs',d.lang.nunique(),'folds',d.groupby('lang').fold.nunique().to_dict())
print(fr.round(4).to_string()); print(fac.round(4).to_string()); print(cor.round(3).to_string()); print(cnt.to_string())
print(fin.round(4).to_string()); print(spd.round(2)); print(trn.round(1))
