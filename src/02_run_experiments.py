"""MODULES 1,3,4(part),5 - controlled training of BPE / WordPiece / Unigram vocabularies, 3 inference
procedures, intrinsic + morphological + language-model evaluation under 10-fold block cross-validation.
Usage: python 02_run_experiments.py POOL_DIR OUT_DIR [n_workers]"""
import os,sys,math,time,random,subprocess,collections,json,itertools
os.environ['RAYON_NUM_THREADS']='1'; os.environ['TOKENIZERS_PARALLELISM']='false'; os.environ['PYTHONHASHSEED']='42'
import numpy as np
from tokenizers import Tokenizer,models,trainers,pre_tokenizers
SEED=42; random.seed(SEED); np.random.seed(SEED)
POOL,OUT=sys.argv[1],sys.argv[2]; NW=int(sys.argv[3]) if len(sys.argv)>3 else 2
LANGS=['en','es','cs','ru','fi','tr']; VS=[4000,8000,16000]; K=10; UNK='<unk>'; ALPHA_R=2.5
MT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'merge_trainer')
CELLS=[('BPE','Merge'),('BPE','MaxMatch'),('BPE','Viterbi'),('WP','Merge'),('WP','MaxMatch'),('WP','Viterbi'),('UNI','MaxMatch'),('UNI','Viterbi')]
NATIVE={('BPE','Merge'),('WP','MaxMatch'),('UNI','Viterbi')}
def load(lg):
    folds=[[] for _ in range(K)]
    for l in open(f'{POOL}/{lg}.txt',encoding='utf-8'):
        f,s=l.rstrip('\n').split('\t',1); folds[int(f)].append([w.split('\x01')[0] for w in s.split(' ')])
    seg=lambda p:{a:b.split(' ') for a,b in (x.rstrip('\n').split('\t') for x in open(p,encoding='utf-8'))}
    return folds,seg(f'{POOL}/{lg}.gold'),seg(f'{POOL}/{lg}.stem')
def merges_for(cnt,mode,mmax,tag):
    p=f'/tmp/{tag}.cnt'; open(p,'w',encoding='utf-8').write(''.join(f'{w}\t{n}\n' for w,n in cnt.items()))
    t=time.perf_counter(); out=subprocess.run([MT,p,str(mmax),mode,'2'],capture_output=True,text=True,check=True).stdout
    os.remove(p); return [tuple(x.split('\t')) for x in out.split('\n') if x], time.perf_counter()-t
def merge_vocab(alpha,merges,V):
    voc=[UNK]+sorted(alpha); seen=set(voc); used=[]
    for a,b in merges:
        if len(seen)>=V: break
        used.append((a,b)); z=a+b
        if z not in seen: seen.add(z); voc.append(z)
    return voc,used
def mk(model):
    t=Tokenizer(model); t.pre_tokenizer=pre_tokenizers.WhitespaceSplit(); return t
def enc(tok,words):
    return [e.tokens for e in tok.encode_batch(words,add_special_tokens=False)]
def kn_bpc(train_seqs,test_seqs,nchars,V):
    """Interpolated Kneser-Ney trigram (D=0.75), base distribution uniform over vocabulary; returns bits/char."""
    D=0.75; c3=collections.Counter(); c2=collections.Counter()
    for s in train_seqs: c3.update(zip(s,s[1:],s[2:]))
    for (a,b,c),n in c3.items(): c2[(a,b)]+=n
    # continuation counts
    n1p_bc=collections.Counter(); n1p_c=collections.Counter(); n1p_b_=collections.Counter()
    h3=collections.Counter(); h3n=collections.Counter()
    for (a,b,c),n in c3.items():
        n1p_bc[(b,c)]+=1; h3[(a,b)]+=1
    for (b,c),n in n1p_bc.items(): n1p_c[c]+=1; n1p_b_[b]+=1
    tot_c=sum(n1p_c.values()); sb=collections.Counter()
    for (b,c),n in n1p_bc.items(): sb[b]+=n
    lp=0.0; m=0
    for s in test_seqs:
        for a,b,c in zip(s,s[1:],s[2:]):
            p1=max(n1p_c.get(c,0)-D,0)/tot_c + (D*len(n1p_c)/tot_c)/V
            den2=sb.get(b,0)
            p2=(max(n1p_bc.get((b,c),0)-D,0)+D*n1p_b_.get(b,0)*p1)/den2 if den2 else p1
            den3=c2.get((a,b),0)
            p3=(max(c3.get((a,b,c),0)-D,0)+D*h3.get((a,b),0)*p2)/den3 if den3 else p2
            lp-=math.log2(p3); m+=1
    return lp/nchars
def seqs(sents,segmap):
    return [['<s>','<s>']+[t for w in s for t in segmap[w]+['</w>']]+['</s>'] for s in sents]
def bounds(toks):
    b=set();p=0
    for t in toks[:-1]: p+=len(t); b.add(p)
    return b
def job(args):
    lg,k=args; folds,gold,stem=load(lg)
    tr=[s for i in range(K) if i!=k for s in folds[i]]; te=folds[k]
    ctr=collections.Counter(w for s in tr for w in s); cte=collections.Counter(w for s in te for w in s)
    alpha=set(''.join(ctr)); okw=[w for w in cte if set(w)<=alpha]; unseen_tok=sum(n for w,n in cte.items() if not set(w)<=alpha)
    te_ok=[s for s in te if all(set(w)<=alpha for w in s)]
    nchars=sum(len(w)+1 for s in te_ok for w in s)
    mmax=16000-1-len(alpha); rows=[]; tag=f'{lg}{k}'
    M={}; ttrain={}
    for mode,name in (('bpe','BPE'),('wp','WP')): M[name],ttrain[name]=merges_for(ctr,mode,mmax,tag+mode)
    trw=list(ctr); gtypes=[w for w in okw if w in gold]; stypes=[w for w in okw if w in stem]
    for V in VS:
        toks={}; vocabs={}
        for name in ('BPE','WP'):
            voc,used=merge_vocab(alpha,M[name],V); vd={t:i for i,t in enumerate(voc)}; vocabs[name]=voc
            toks[(name,'Merge')]=mk(models.BPE(vd,used,unk_token=UNK))
            toks[(name,'MaxMatch')]=mk(models.WordPiece(vd,unk_token=UNK,continuing_subword_prefix='',max_input_chars_per_word=1000))
        t0=time.perf_counter(); ut=mk(models.Unigram())
        ut.train_from_iterator((w for w,n in ctr.items() for _ in range(n)),trainers.UnigramTrainer(vocab_size=V,special_tokens=[UNK],unk_token=UNK,
              initial_alphabet=sorted(alpha),max_piece_length=16,shrinking_factor=0.75,n_sub_iterations=2,show_progress=False))
        tu=time.perf_counter()-t0
        uj=json.loads(ut.to_str())['model']; upieces=[(p,s) for p,s in uj['vocab']]; vocabs['UNI']=[p for p,_ in upieces]
        uvd={p:i for i,(p,_) in enumerate(upieces)}
        toks[('UNI','Viterbi')]=ut; toks[('UNI','MaxMatch')]=mk(models.WordPiece(uvd,unk_token=UNK,continuing_subword_prefix='',max_input_chars_per_word=1000))
        for name in ('BPE','WP'):   # unigram log-probabilities for merge vocabularies from their native segmentation of training data
            nat=toks[(name,'Merge')]; pc=collections.Counter()
            for w,tt in zip(trw,enc(nat,trw)): 
                for t in tt: pc[t]+=ctr[w]
            Z=sum(pc.values())+0.5*len(vocabs[name])
            pieces=[(t,math.log((pc.get(t,0)+0.5)/Z)) for t in vocabs[name]]
            toks[(name,'Viterbi')]=mk(models.Unigram(pieces,0,False))
        for vname,inf in CELLS:
            tok=toks[(vname,inf)]; Vn=len(vocabs[vname])
            t0=time.perf_counter(); seg_te=dict(zip(okw,enc(tok,okw))); dt=time.perf_counter()-t0
            seg_tr=dict(zip(trw,enc(tok,trw)))
            ntok=sum(len(seg_te[w])*n for w,n in cte.items() if w in seg_te); nw=sum(n for w,n in cte.items() if w in seg_te)
            unk=sum(t==UNK for w in okw for t in seg_te[w])
            freq=collections.Counter()
            for w,n in cte.items():
                if w in seg_te:
                    for t in seg_te[w]: freq[t]+=n
            p=np.array(list(freq.values()),float); p/=p.sum()
            renyi=(1/(1-ALPHA_R))*math.log(np.sum(p**ALPHA_R))/math.log(Vn)
            single=sum(n for w,n in cte.items() if w in seg_te and len(seg_te[w])==1)/nw
            tp=fp=fn=0
            for w in gtypes:
                g=bounds(gold[w]); pr=bounds(seg_te[w]); tp+=len(g&pr); fp+=len(pr-g); fn+=len(g-pr)
            P=tp/(tp+fp) if tp+fp else 0; R=tp/(tp+fn) if tp+fn else 0; F=2*P*R/(P+R) if P+R else 0
            srec=np.mean([len(stem[w][0]) in bounds(seg_te[w]) for w in stypes]) if stypes else float('nan')
            sexact=np.mean([seg_te[w][0]==stem[w][0] for w in stypes]) if stypes else float('nan')
            bpc=kn_bpc(seqs(tr,seg_tr),seqs(te_ok,seg_te),nchars,Vn+3)
            rows.append(dict(lang=lg,fold=k,V=V,vocab=vname,infer=inf,native=int((vname,inf) in NATIVE),vsize=Vn,alpha=len(alpha),
                 fertility=ntok/nw,renyi=renyi,single=single,util=len(freq)/Vn,unk_rate=unk/max(1,ntok),unseen_char_tok=unseen_tok/sum(cte.values()),
                 bP=P,bR=R,bF1=F,n_gold=len(gtypes),stem_rec=srec,stem_first=sexact,n_stem=len(stypes),bpc=bpc,
                 enc_us_per_word=1e6*dt/len(okw),train_s=(ttrain[vname] if vname!='UNI' else tu)))
    import pandas as pd; pd.DataFrame(rows).to_csv(f'{OUT}/raw_{lg}_{k}.csv',index=False)
    return lg,k
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs(OUT,exist_ok=True)
    todo=[(l,k) for l in LANGS for k in range(K) if not os.path.exists(f'{OUT}/raw_{l}_{k}.csv')]
    if len(sys.argv)>4: todo=todo[:int(sys.argv[4])]
    with Pool(NW) as pool:
        for lg,k in pool.imap_unordered(job,todo): print('done',lg,k,time.strftime('%H:%M:%S'),flush=True)
