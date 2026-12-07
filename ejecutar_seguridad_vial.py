"""Pipeline CPU: ejecutar desde la raiz de Transporte360 AI."""
from pathlib import Path
import argparse, subprocess, sys, json, time, random, hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
import joblib
from tqdm import tqdm

B=Path(__file__).resolve().parent
M=B/'modulo_2_seguridad_vial'; P=M/'datos/procesados'; R=M/'resultados/entrenamiento'; S=M/'modelos'
for p in (P,R,S): p.mkdir(parents=True,exist_ok=True)
CL=['other_activities','safe_driving','talking_phone','texting_phone','turning']
torch.set_num_threads(2)

def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def dump(p,d):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8'); t.replace(p)

def prepare():
    script=M/'src/preparar_particiones.py'
    txt=script.read_text(encoding='utf-8')
    old='pd.factorize(raices)[0]'
    if old in txt: script.write_text(txt.replace(old,'pd.factorize(np.asarray(raices, dtype=np.int64))[0]'),encoding='utf-8')
    if not (P/'particiones.csv').exists(): subprocess.run([sys.executable,str(script)],check=True)
    d=pd.read_csv(P/'particiones.csv')
    assert len(d)==7276 and d.archivo.is_unique
    assert (d.groupby('grupo').particion.nunique()==1).all()
    assert d.groupby('particion').clase.nunique().eq(5).all()
    print(pd.crosstab(d.clase,d.particion),flush=True)
    if d.groupby('grupo').size().max()>len(d)*.25: raise RuntimeError('Grupo gigante: revisar agrupacion antes de entrenar')
    counts=d.particion.value_counts(normalize=True)
    if abs(counts['entrenamiento']-.7)>.1 or any(abs(counts[k]-.15)>.07 for k in ['validacion','prueba']): raise RuntimeError('Particion demasiado desbalanceada')
    return d

def cache(d):
    key=hashlib.sha256((P/'particiones.csv').read_bytes()).hexdigest()[:16]
    f=P/f'cache_local_{key}.npz'
    if f.exists():
        with np.load(f) as z: return z['x'],z['features']
    x=np.empty((len(d),3,96,96),np.uint8)
    for i,a in enumerate(tqdm(d.archivo,desc='Redimensionando')):
        with Image.open(M/'datos/originales'/a) as im:
            im=ImageOps.exif_transpose(im).convert('RGB').resize((96,96),Image.Resampling.BILINEAR)
            x[i]=np.asarray(im).transpose(2,0,1)
    model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).eval()
    # Congelar hasta antes de la ultima convolucion 1x1; guardar mapas espaciales.
    trunk=model.features[:-1]; fs=[]
    with torch.inference_mode():
        for i in tqdm(range(0,len(x),32),desc='Extraccion MobileNet'):
            fs.append(trunk(normalize(torch.from_numpy(x[i:i+32]))).numpy().astype(np.float16))
    features=np.concatenate(fs)
    np.savez(f,x=x,features=features)
    return x,features

def normalize(x):
    return (x.float()/255-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]

class CNN(nn.Module):
    def __init__(self,width=12,drop=.1):
        super().__init__(); layers=[]; a=3
        for b in [width,width*2,width*4]:
            layers.extend([nn.Conv2d(a,b,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)]); a=b
        self.features=nn.Sequential(*layers); self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(drop),nn.Linear(a,5))
    def forward(self,x): return self.head(self.features(x))

class Transfer(nn.Module):
    def __init__(self,drop=.1,pretrained=True):
        super().__init__(); m=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.features=m.features[-1]; self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(drop),nn.Linear(576,5))
    def forward(self,x): return self.head(self.features(x))

def metrics(y,p):
    pred=p.argmax(1); pr,re,f,_=precision_recall_fscore_support(y,pred,labels=range(5),zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=range(5),average='macro',zero_division=0)),**{f'{k}_{c}':float(v[i]) for k,v in [('precision',pr),('recall',re),('f1',f)] for i,c in enumerate(CL)})

def predict(model,loader,arch):
    model.eval(); ps=[]; ys=[]; loss=0; n=0
    with torch.no_grad():
        for x,y in loader:
            z=model(normalize(x) if arch=='cnn' else x.float()); loss+=nn.functional.cross_entropy(z,y,reduction='sum').item(); n+=len(y); ps.append(z.softmax(1).numpy()); ys.append(y.numpy())
    return np.concatenate(ys),np.concatenate(ps),loss/n

def run(arch,cfg,s,name,arrays,y,idx,epochs,final=False):
    meta=R/f'{name}.json'; ck=S/f'{name}.pt'; hist=R/f'{name}_historial.csv'
    signature=dict(arch=arch,cfg=cfg,seed=s,epochs=epochs,partition=hashlib.sha256((P/'particiones.csv').read_bytes()).hexdigest(),final=final)
    if meta.exists() and ck.exists() and hist.exists():
        old=json.loads(meta.read_text());
        if old['signature']==signature: print(name,'reutilizado',flush=True); return old['result']
    seed(s); start=time.perf_counter(); model=CNN(cfg['width'],cfg['drop']) if arch=='cnn' else Transfer(cfg['drop'])
    a=arrays[0 if arch=='cnn' else 1]
    loaders={k:DataLoader(TensorDataset(torch.from_numpy(a[v]),torch.from_numpy(y[v])),batch_size=128,shuffle=k=='entrenamiento',generator=torch.Generator().manual_seed(s),num_workers=0) for k,v in idx.items() if k!='prueba' or final}
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd']); best=-1; state=None; history=[]; stale=0
    for ep in range(epochs):
        model.train(); total=0; n=0
        for x,t in loaders['entrenamiento']:
            x=normalize(x) if arch=='cnn' else x.float()
            if arch=='cnn' and cfg['augment']:
                mask=torch.rand(len(x))<.5; x[mask]=x[mask].flip(-1)
            opt.zero_grad(); loss=nn.functional.cross_entropy(model(x),t); loss.backward(); opt.step(); total+=loss.item()*len(t); n+=len(t)
        yy,pp,vl=predict(model,loaders['validacion'],arch); score=metrics(yy,pp)['macro_f1']; history.append(dict(epoch=ep+1,train_loss=total/n,val_loss=vl,val_f1=score))
        if score>best+1e-7: best=score; state={k:v.detach().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=2: break
    model.load_state_dict(state); yy,pp,_=predict(model,loaders['validacion'],arch)
    result=dict(name=name,arch=arch,seed=s,val_f1=best,seconds=time.perf_counter()-start,epochs=len(history),parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if final:
        yy,pp,_=predict(model,loaders['prueba'],arch); result.update(metrics(yy,pp)); np.savez_compressed(R/f'{name}_pred.npz',y=yy,p=pp)
    torch.save(dict(state_dict=state,arch=arch,cfg=cfg,classes=CL),ck); pd.DataFrame(history).to_csv(hist,index=False); dump(meta,dict(signature=signature,result=result)); print(result,flush=True); return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--piloto',action='store_true'); ap.add_argument('--semillas',type=int,default=30); ap.add_argument('--epocas',type=int,default=6); args=ap.parse_args()
    d=prepare(); arrays=cache(d); y=d.clase_id.to_numpy(dtype=np.int64); idx={k:np.flatnonzero(d.particion.to_numpy()==k) for k in ['entrenamiento','validacion','prueba']}
    # Baseline: pooling de mapas de la red completamente congelada.
    m=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).eval(); feats=[]
    with torch.inference_mode():
        for i in range(0,len(y),128): feats.append(m.features[-1](torch.from_numpy(arrays[1][i:i+128]).float()).mean((2,3)).numpy())
    f=np.concatenate(feats); best=-1; baseline=None; rows=[]
    for c in [.1,1,10]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500)); model.fit(f[idx['entrenamiento']],y[idx['entrenamiento']]); score=metrics(y[idx['validacion']],model.predict_proba(f[idx['validacion']]))['macro_f1']; rows.append(dict(C=c,val_f1=score))
        if score>best: best=score; baseline=model
    joblib.dump(baseline,S/'logistica_imagenes.joblib'); pd.DataFrame(rows).to_csv(R/'busqueda_baseline.csv',index=False)
    p=baseline.predict_proba(f[idx['prueba']]); np.savez_compressed(R/'baseline_pred.npz',y=y[idx['prueba']],p=p); dump(R/'baseline.json',metrics(y[idx['prueba']],p))
    configs=[dict(width=12,drop=.1,lr=.001,wd=.0001,augment=False),dict(width=16,drop=.2,lr=.001,wd=.001,augment=True),dict(width=12,drop=0.,lr=.0003,wd=.0001,augment=False)]
    if args.piloto:
        for arch in ['cnn','transfer']: run(arch,configs[0],42,f'piloto_{arch}',arrays,y,idx,2)
        return
    allrows=[]
    for arch in ['cnn','transfer']:
        search=[run(arch,c,42,f'busqueda_{arch}_{i}',arrays,y,idx,args.epocas) for i,c in enumerate(configs)]; pd.DataFrame(search).to_csv(R/f'busqueda_{arch}.csv',index=False)
        cfg=configs[max(range(len(search)),key=lambda i:search[i]['val_f1'])]; rows=[]
        for s in range(args.semillas):
            rows.append(run(arch,cfg,s,f'final_{arch}_{s:02d}',arrays,y,idx,args.epocas,True)); pd.DataFrame(rows).to_csv(R/f'resultados_{arch}.csv',index=False)
        winner=max(rows,key=lambda r:r['val_f1']); import shutil; shutil.copy2(S/f"{winner['name']}.pt",S/f'{arch}_definitivo.pt'); dump(R/f'mejor_{arch}.json',winner); allrows+=rows
    df=pd.DataFrame(allrows); df.to_csv(R/'resultados_completos.csv',index=False); df.groupby('arch')[['accuracy','macro_f1','seconds']+[c for c in df if c.startswith(('precision_','recall_','f1_'))]].agg(['mean','std','min','max']).to_csv(R/'resumen.csv'); print('PIPELINE FINALIZADO',flush=True)
if __name__=='__main__': main()
