from main import *
import hashlib

def main():
    torch.set_num_threads(2)
    t=time.perf_counter(); X,y=load(ROOT/'data/FordA_TRAIN.ts'); Xt,yt=load(ROOT/'data/FordA_TEST.ts'); assert len(yt)==1320
    out=ROOT/'results'; split=pd.read_csv(out/'split.csv'); tr=split.loc[split.split=='train','index'].to_numpy(); va=split.loc[split.split=='validation','index'].to_numpy()
    m=pd.read_csv(out/'metrics.csv'); m=m[m.split=='validation'].copy(); df=pd.read_csv(out/'predictions.csv'); df=df[df.split=='validation'].copy(); rows=[]; preds=[]
    configs=[('CNN-11',(11,),True),('Inception-5-11-21',(5,11,21),False),('Inception-3-5-7',(3,5,7),False),('Inception-11-21-41',(11,21,41),False),('Inception-11-11-11',(11,11,11),False),('Inception-single-11',(11,),False)]
    knn=KNeighborsClassifier(n_neighbors=5).fit(X[tr],y[tr]); models=[('kNN',lambda a,b:knn.predict_proba(a)[:,1])]
    for name,ks,cnn in configs:
        model=Net(ks,cnn); model.load_state_dict(torch.load(ROOT/'checkpoints'/f'{name}.pt',map_location='cpu',weights_only=True)); models.append((name,lambda a,b,model=model:predict(model,loader(a,b))))
    for name,fn in models:
        pv=fn(X[va],y[va]); old=df[df.model==name].probability.to_numpy(); assert np.allclose(pv,old,atol=1e-5),name
        p=fn(Xt,yt); base=m[m.model==name].iloc[0]; rows.append(dict(model=name,split='test',parameters=base.parameters,seconds=base.seconds,**metrics(yt,p))); preds.extend(dict(model=name,split='test',index=i,label=int(y),probability=float(v)) for i,(y,v) in enumerate(zip(yt,p)))
    m=pd.concat([m,pd.DataFrame(rows)],ignore_index=True); df=pd.concat([df,pd.DataFrame(preds)],ignore_index=True); m.to_csv(out/'metrics.csv',index=False); df.to_csv(out/'predictions.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for name in ['CNN-11','Inception-5-11-21']:
        d=df[(df.model==name)&(df.split=='test')]; fpr,tpr,_=roc_curve(d.label,d.probability); ax[0].plot(fpr,tpr,label=name)
    ax[0].plot([0,1],[0,1],'--'); ax[0].set(xlabel='FPR',ylabel='TPR',title='ROC (official test)'); ax[0].legend(); d=m[(m.split=='test')&m.model.str.startswith('Inception')]; ax[1].barh(d.model,d.F1); ax[1].set(xlim=(0,1),xlabel='F1',title='Official test'); fig.tight_layout(); fig.savefig(out/'roc_ablation.png',dpi=180); plt.close(fig)
    info=json.loads((out/'run_info.json').read_text()); info.update(official_test=True,test_count=len(yt),test_class_counts=np.bincount(yt).tolist(),test_evaluation_seconds=time.perf_counter()-t,test_sha256=hashlib.sha256((ROOT/'data/FordA_TEST.ts').read_bytes()).hexdigest(),evaluation='saved checkpoints; validation predictions verified'); (out/'run_info.json').write_text(json.dumps(info,indent=2)); print(m.to_string(index=False)); print(info)
if __name__=='__main__': main()
