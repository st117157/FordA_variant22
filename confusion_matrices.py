"""Build confusion matrices from saved predictions, without retraining."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent

def main():
    out = ROOT / 'results'
    df = pd.read_csv(out / 'predictions.csv')
    metrics = pd.read_csv(out / 'metrics.csv')
    rows = []
    for split in ('test', 'validation'):
        part = df[df.split == split]
        if part.empty:
            continue
        n = 1320 if split == 'test' else 400
        fig, axes = plt.subplots(3, 3, figsize=(10, 9.4), layout='constrained')
        for ax, (name, d) in zip(axes.flat, part.groupby('model', sort=False)):
            d = d.sort_values('index')
            assert np.array_equal(d['index'], np.arange(n)), (split, name)
            y = d.label.to_numpy(); p = d.probability.to_numpy(); pred = p >= .5
            assert np.isin(y, [0, 1]).all() and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            if split == 'test':
                lines = (ROOT / 'data/FordA_TEST.ts').read_text().splitlines()
                labels = np.array([int(l.rsplit(':',1)[1]) == 1 for l in lines[lines.index('@data')+1:] if l.strip() and not l.startswith('#')])
                assert np.array_equal(y, labels)
            cm = confusion_matrix(y, pred, labels=[0, 1]); tn, fp, fn, tp = cm.ravel()
            m = metrics[(metrics.model == name) & (metrics.split == split)].iloc[0]
            assert np.allclose([f1_score(y,pred),balanced_accuracy_score(y,pred),roc_auc_score(y,p)], [m.F1,m.balanced_accuracy,m.ROC_AUC], atol=1e-10)
            rows.append(dict(model=name,split=split,TN=tn,FP=fp,FN=fn,TP=tp,total=n,errors=fp+fn,accuracy=(tn+tp)/n))
            frac = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(frac, cmap='Blues', vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j,i,f'{cm[i,j]}\n{frac[i,j]:.1%}',ha='center',va='center',fontsize=12,color='white' if frac[i,j]>.55 else 'black')
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['−1','+1'],yticklabels=['−1','+1'],title=name,xlabel='Прогноз',ylabel='Истинный класс')
            ax.tick_params(length=0)
        for ax in list(axes.flat)[part.model.nunique():]: ax.axis('off')
        fig.savefig(out / f'confusion_matrices_{split}.png', dpi=220, bbox_inches='tight'); plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'confusion_matrices.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == '__main__': main()
