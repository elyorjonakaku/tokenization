"""MODULE 2 - build token-matched corpora and gold morphology from public resources.
Usage: python 01_prepare_data.py DATA_DIR POOL_DIR"""
import sys,glob,random,unicodedata,zipfile,re,collections
D,P=sys.argv[1],sys.argv[2]; SEED=42; TARGET=330000; BLOCK=25; K=10
LANGS={'en':(['UD_English-EWT','UD_English-GUM'],'eng'),'es':(['UD_Spanish-AnCora'],'spa'),
 'cs':(['UD_Czech-PDT'],'ces'),'ru':(['UD_Russian-SynTagRus'],'rus'),
 'fi':(['UD_Finnish-TDT','UD_Finnish-FTB'],'fin'),
 'tr':(['UD_Turkish-BOUN','UD_Turkish-Kenet','UD_Turkish-Penn','UD_Turkish-Tourism','UD_Turkish-IMST'],None)}
nfc=lambda s:unicodedata.normalize('NFC',s)
def read(path):
    sent=[];skip=0
    for line in open(path,encoding='utf-8'):
        line=line.rstrip('\n')
        if not line:
            if sent: yield sent
            sent=[];skip=0;continue
        if line[0]=='#': continue
        c=line.split('\t')
        if '.' in c[0]: continue
        form=nfc(c[1]).replace(' ','').replace('\u00a0','')
        if not form: continue
        if '-' in c[0]:
            a,b=map(int,c[0].split('-')); sent.append((form,'_','')); skip=b; continue
        if int(c[0])<=skip: continue
        sent.append((form,c[3],nfc(c[2])))
    if sent: yield sent
def gold(code):
    g={}
    if code is None: return g
    if code=='fin':
        for l in open(f'{D}/um_fin/fin.segmentations',encoding='utf-8'):
            c=l.rstrip('\n').split('\t')
            if len(c)<4 or c[3]=='-' : continue
            m=[nfc(x) for x in c[3].split('|') if x]
            if len(m)>1 and ''.join(m)==nfc(c[1]): g.setdefault(nfc(c[1]),m)
    else:
        for s in ('train','dev','test.gold'):
            for l in open(f'{D}/sig22/data/{code}.word.{s}.tsv',encoding='utf-8'):
                c=l.rstrip('\n').split('\t')
                if len(c)<2: continue
                m=[nfc(x) for x in c[1].replace(' @@','|').split('|') if x]
                if len(m)>1 and ''.join(m)==nfc(c[0]): g.setdefault(nfc(c[0]),m)
    return g
for lg,(tbs,code) in LANGS.items():
    sents=[];seen=set()
    for tb in tbs:
        for f in sorted(glob.glob(f'{D}/{tb}/*.conllu')):
            for s in read(f):
                k=' '.join(w for w,_,_ in s)
                if k in seen: continue      # exact-duplicate sentences removed (no train/test overlap)
                seen.add(k); sents.append(s)
    blocks=[sents[i:i+BLOCK] for i in range(0,len(sents),BLOCK)]
    rnd=random.Random(SEED); rnd.shuffle(blocks)
    keep=[];n=0
    for b in blocks:
        if n>=TARGET: break
        keep.append(b); n+=sum(map(len,b))
    voc=collections.Counter(); stem={}
    with open(f'{P}/{lg}.txt','w',encoding='utf-8') as o:
        for i,b in enumerate(keep):
            for s in b:
                o.write(f'{i%K}\t'+' '.join(f'{w}\x01{t}' for w,t,_ in s)+'\n')
                for w,t,l in s:
                    voc[w]+=1
                    if t in('NOUN','VERB','ADJ','PROPN','ADV') and w.isalpha() and len(l)>=2 and len(w)>len(l) and w.startswith(l): stem.setdefault(w,len(l))
    g=gold(code); ng=0
    with open(f'{P}/{lg}.gold','w',encoding='utf-8') as o:
        for w in sorted(voc):
            if w in g: o.write(f'{w}\t{" ".join(g[w])}\n'); ng+=1
    with open(f'{P}/{lg}.stem','w',encoding='utf-8') as o:
        for w in sorted(stem): o.write(f'{w}\t{w[:stem[w]]} {w[stem[w]:]}\n')
    ch=set(''.join(voc)); nt=sum(voc.values())
    print(lg,'sent',sum(map(len,keep)),'tok',nt,'types',len(voc),'hapax',sum(v==1 for v in voc.values()),'chars',len(ch),
      'meanlen %.2f'%(sum(len(w)*c for w,c in voc.items())/nt),'gold',ng,'stem',len(stem),sep='\t')
