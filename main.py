import argparse, time, copy, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, roc_curve
from scipy.signal import welch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def load(path):
    X=[]; y=[]; active=False
    for line in path.read_text().splitlines():
        line=line.strip()
        if line.lower()=='@data': active=True; continue
        if not active or not line or line.startswith('#'): continue
        a,b=line.rsplit(':',1); X.append(np.fromstring(a,sep=',',dtype=np.float32)); y.append(int(b))
    X=np.stack(X); y=np.array(y)
    assert X.shape[1]==500 and np.isfinite(X).all() and set(y)=={-1,1}
    return X,(y==1).astype('int64')

class Net(nn.Module):
    def __init__(self,kernels,cnn=False):
        super().__init__(); self.cnn=cnn
        self.branches=nn.ModuleList([nn.Conv1d(1,24 if cnn else 6,k,padding=k//2,bias=False) for k in kernels]); c=24 if cnn else 6*(len(kernels)+1)
        if not cnn: self.pool=nn.Sequential(nn.MaxPool1d(3,stride=1,padding=1),nn.Conv1d(1,6,1,bias=False))
        self.head=nn.Sequential(nn.BatchNorm1d(c),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(c,2))
    def forward(self,x):
        z=[b(x) for b in self.branches]
        if not self.cnn: z.append(self.pool(x))
        return self.head(torch.cat(z,1))

def loader(X,y,shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(X[:,None,:]),torch.from_numpy(y)),batch_size=128,shuffle=shuffle)

@torch.no_grad()
def predict(model,dl):
    model.eval(); return np.concatenate([model(x).softmax(1)[:,1].numpy() for x,y in dl])

def metrics(y,p):
    return dict(F1=f1_score(y,p>=.5,zero_division=0),balanced_accuracy=balanced_accuracy_score(y,p>=.5),ROC_AUC=roc_auc_score(y,p))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=35); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--threads',type=int,default=2); args=ap.parse_args(); assert 1<=args.epochs<=35
    torch.set_num_threads(args.threads); X,y=load(ROOT/'data/FordA_TRAIN.ts'); assert len(y)==3601
    sub,_=train_test_split(np.arange(len(y)),train_size=2000,stratify=y,random_state=args.seed)
    tr,va=train_test_split(sub,test_size=.2,stratify=y[sub],random_state=args.seed)
    test=ROOT/'data/FordA_TEST.ts'; has=test.exists(); splits={'validation':(X[va],y[va])}
    if has:
        Xt,yt=load(test); assert len(yt)==1320; splits['test']=(Xt,yt)
    out=ROOT/'results'; out.mkdir(exist_ok=True); (ROOT/'checkpoints').mkdir(exist_ok=True)
    pd.DataFrame({'index':np.r_[tr,va],'split':['train']*len(tr)+['validation']*len(va)}).to_csv(out/'split.csv',index=False)
    print('Data:',X.shape,np.bincount(y), 'train:',np.bincount(y[tr]), 'validation:',np.bincount(y[va]),flush=True)
    rows=[]; preds=[]; hist=[]; start=time.perf_counter()
    def record(name,fn,params,elapsed):
        for split,(a,b) in splits.items():
            p=fn(a,b); rows.append(dict(model=name,split=split,parameters=params,seconds=elapsed,**metrics(b,p)))
            preds.extend(dict(model=name,split=split,index=i,label=int(t),probability=float(v)) for i,(t,v) in enumerate(zip(b,p)))
            print(rows[-1],flush=True)
    t=time.perf_counter(); knn=KNeighborsClassifier(n_neighbors=5).fit(X[tr],y[tr]); record('kNN',lambda a,b:knn.predict_proba(a)[:,1],0,time.perf_counter()-t)
    configs=[('CNN-11',(11,),True),('Inception-5-11-21',(5,11,21),False),('Inception-3-5-7',(3,5,7),False),('Inception-11-21-41',(11,21,41),False),('Inception-11-11-11',(11,11,11),False),('Inception-single-11',(11,),False)]
    for name,ks,cnn in configs:
        torch.manual_seed(args.seed); model=Net(ks,cnn); opt=torch.optim.AdamW(model.parameters(),lr=.003); loss=nn.CrossEntropyLoss(); best=-1; t=time.perf_counter(); train=loader(X[tr],y[tr],True); val=loader(X[va],y[va])
        for epoch in range(args.epochs):
            model.train(); total=0
            for a,b in train:
                opt.zero_grad(); l=loss(model(a),b); l.backward(); opt.step(); total+=l.item()*len(b)
            m=metrics(y[va],predict(model,val)); hist.append(dict(model=name,epoch=epoch+1,loss=total/len(tr),**m))
            if m['F1']>best: best=m['F1']; state=copy.deepcopy(model.state_dict())
        model.load_state_dict(state); torch.save(state,ROOT/'checkpoints'/f'{name}.pt'); record(name,lambda a,b:predict(model,loader(a,b)),sum(p.numel() for p in model.parameters()),time.perf_counter()-t)
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False); pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
    fig,ax=plt.subplots(2,1,figsize=(10,6)); scales=[]
    for c in [0,1]:
        a=X[tr][y[tr]==c]; f,p=welch(a,fs=1,nperseg=250,axis=1); p=p.mean(0); peak=f[1:][np.argmax(p[1:])]; scales.append({'label':2*c-1,'peak_cycles_per_sample':float(peak),'period_samples':float(1/peak)})
        ax[0].plot(a[0],label=f'class {2*c-1}',alpha=.85); ax[1].plot(f,p,label=f'class {2*c-1}')
    ax[0].set(xlabel='Sample',ylabel='Amplitude'); ax[1].set(xlabel='Cycles/sample',ylabel='Mean PSD',xlim=(0,.2)); [a.legend() for a in ax]; fig.tight_layout(); fig.savefig(out/'signals_psd.png',dpi=180); plt.close(fig)
    pd.DataFrame(scales).to_csv(out/'spectral_peaks.csv',index=False)
    df=pd.DataFrame(preds); m=pd.DataFrame(rows); split='test' if has else 'validation'; fig,ax=plt.subplots(1,2,figsize=(12,5))
    for name in ['CNN-11','Inception-5-11-21']:
        d=df[(df.model==name)&(df.split==split)]; fpr,tpr,_=roc_curve(d.label,d.probability); ax[0].plot(fpr,tpr,label=name)
    ax[0].plot([0,1],[0,1],'--'); ax[0].set(xlabel='FPR',ylabel='TPR',title=f'ROC ({split})'); ax[0].legend(); d=m[(m.split==split)&m.model.str.startswith('Inception')]; ax[1].barh(d.model,d.F1); ax[1].set(xlim=(0,1),xlabel='F1',title=split); fig.tight_layout(); fig.savefig(out/'roc_ablation.png',dpi=180); plt.close(fig)
    (out/'run_info.json').write_text(json.dumps(dict(seed=args.seed,epochs=args.epochs,train=len(tr),validation=len(va),official_test=has,seconds=time.perf_counter()-start,torch=str(torch.__version__),threads=args.threads),indent=2))
if __name__=='__main__': main()
