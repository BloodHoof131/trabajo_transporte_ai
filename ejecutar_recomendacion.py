from pathlib import Path
import argparse, json, time, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import OneHotEncoder
from sklearn.decomposition import TruncatedSVD
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
B=Path(__file__).resolve().parent/'modulo_3_recomendacion'; O=B/'datos/originales'; P=B/'datos/procesados'; R=B/'resultados'; M=B/'modelos'
for p in (P,R,M,R/'figuras'): p.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
def read(name):
    paths=list(O.rglob(name)); assert len(paths)==1,(name,paths); return pd.read_csv(paths[0])
def save(obj,p):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(p)
class Net(nn.Module):
    def __init__(self,nu,ni,cu,ci,d,drop):
        super().__init__(); self.u=nn.Embedding(nu,d); self.i=nn.Embedding(ni,d); self.net=nn.Sequential(nn.Linear(2*d+cu+ci,64),nn.ReLU(),nn.Dropout(drop),nn.Linear(64,1))
    def forward(self,u,i,uc,ic): return self.net(torch.cat([self.u(u),self.i(i),uc[u],ic[i]],-1)).squeeze(-1)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--semillas',type=int,default=30); ap.add_argument('--epocas',type=int,default=20); a=ap.parse_args()
    u=read('Final_Updated_Expanded_Users.csv').drop(columns=['Name','Email'],errors='ignore').sort_values('UserID').reset_index(drop=True)
    i=read('Expanded_Destinations.csv').sort_values('DestinationID').reset_index(drop=True)
    h=read('Final_Updated_Expanded_UserHistory.csv'); r=read('Final_Updated_Expanded_Reviews.csv')
    um={v:k for k,v in enumerate(u.UserID)}; im={v:k for k,v in enumerate(i.DestinationID)}; nu,ni=len(u),len(i)
    # Positive implicit feedback: observed visit or review, regardless of rating.
    e=pd.concat([h[['UserID','DestinationID']],r[['UserID','DestinationID']]]).drop_duplicates().reset_index(drop=True); e['u']=e.UserID.map(um); e['i']=e.DestinationID.map(im); assert e[['u','i']].notna().all().all(); e=e.astype({'u':int,'i':int})
    rng=np.random.default_rng(42); parts=[]
    for uid,g in e.groupby('u'):
        ids=rng.permutation(g.index); n=len(ids)
        for j,k in enumerate(ids):
            # Keep one training interaction when possible; singletons held out by user.
            split=('prueba' if uid%2==0 else 'validacion') if n==1 else ('prueba' if j==0 else 'validacion' if j==1 and n>=3 else 'entrenamiento')
            parts.append((int(e.loc[k,'u']),int(e.loc[k,'i']),split))
    e=pd.DataFrame(parts,columns=['u','i','particion']); e.to_csv(P/'interacciones.csv',index=False); u.to_csv(P/'usuarios.csv',index=False); i.to_csv(P/'destinos.csv',index=False)
    train=e[e.particion=='entrenamiento']; val=e[e.particion=='validacion']; test=e[e.particion=='prueba']; assert len(train) and len(val) and len(test)
    mat=np.zeros((nu,ni),np.float32); mat[train.u,train.i]=1; pop=mat.sum(0); seen=mat.astype(bool); cold=~seen.any(1)
    # Fit content encoders on public catalog/profile fields, not interaction outcomes.
    ue=OneHotEncoder(handle_unknown='ignore',sparse_output=False); ie=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    uc=torch.tensor(ue.fit_transform(u[['Preferences']].fillna('').astype(str)),dtype=torch.float32); ic=torch.tensor(ie.fit_transform(i[['Type','State']].fillna('').astype(str)),dtype=torch.float32)
    joblib.dump((ue,ie),M/'codificadores.joblib')
    pref=np.array([[str(t).lower() in str(p).lower().split(', ') for t in i.Type] for p in u.Preferences],dtype=float)
    popularity=np.broadcast_to(pop,(nu,ni)).copy(); content=pref*2+pop/(max(pop.max(),1)+1)
    svd=TruncatedSVD(n_components=min(16,nu-1,ni-1),random_state=42); mf=svd.fit_transform(mat)@svd.components_; mf[cold]=pop; joblib.dump(svd,M/'factorizacion.joblib')
    def evaluate(scores,part,k=10,subset=None):
        rows=[]; rec=[]
        for uid,g in part.groupby('u'):
            if subset is not None and not subset[uid]: continue
            s=scores[uid].copy(); s[seen[uid]]=-np.inf; top=np.argsort(-s,kind='stable')[:k]; hit=np.isin(top,g.i); n=len(g); rows.append([hit.mean(),hit.sum()/n,(hit/np.log2(np.arange(k)+2)).sum()/ (1/np.log2(np.arange(min(k,n))+2)).sum()]); rec.extend(top.tolist())
        if not rows:return dict(usuarios=0,precision=None,recall=None,ndcg=None,cobertura=None,concentracion_top10=None)
        v=np.mean(rows,0); popular=np.argsort(-pop,kind='stable')[:max(1,ni//10)]; return dict(usuarios=len(rows),precision=float(v[0]),recall=float(v[1]),ndcg=float(v[2]),cobertura=len(set(rec))/ni,concentracion_top10=float(np.isin(rec,popular).mean()))
    def fit(d,drop,lr,seed):
        torch.manual_seed(seed); rng=np.random.default_rng(seed); model=Net(nu,ni,uc.shape[1],ic.shape[1],d,drop); opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-4); hist=[]; best=-1; state=None
        def scores():
            model.eval(); out=[]
            with torch.no_grad():
                for uid in range(nu):
                    if cold[uid]: out.append(content[uid]); continue
                    out.append(model(torch.full((ni,),uid,dtype=torch.long),torch.arange(ni),uc,ic).numpy())
            return np.array(out)
        start=time.perf_counter()
        for ep in range(a.epocas):
            model.train(); us=np.repeat(train.u.to_numpy(),4); pos=np.repeat(train.i.to_numpy(),4); neg=rng.integers(ni,size=len(us)); bad=seen[us,neg]
            while bad.any(): neg[bad]=rng.integers(ni,size=bad.sum()); bad=seen[us,neg]
            uu=np.concatenate([us,us]); ii=np.concatenate([pos,neg]); yy=np.concatenate([np.ones(len(us)),np.zeros(len(us))]); order=rng.permutation(len(uu)); losses=[]
            for ix in np.array_split(order,max(1,int(np.ceil(len(order)/256)))):
                opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(model(torch.tensor(uu[ix]),torch.tensor(ii[ix]),uc,ic),torch.tensor(yy[ix],dtype=torch.float32)); loss.backward(); opt.step(); losses.append(loss.item())
            # Evaluate only validation; cold profiles use deterministic content fallback.
            sc=scores(); metric=evaluate(sc,val)['ndcg']; hist.append(dict(epoca=ep+1,loss_train=float(np.mean(losses)),ndcg_val=metric))
            if metric>best: best=metric; state={k:v.clone() for k,v in model.state_dict().items()}; bestep=ep+1
            if ep+1-bestep>=4: break
        model.load_state_dict(state); sc=scores(); return model,sc,best,hist,time.perf_counter()-start
    configs=[(8,0.0,.003),(16,.1,.003),(32,.2,.001)]; search=[]
    for j,c in enumerate(configs):
        model,sc,v,hist,t=fit(*c,42); search.append(dict(config=j,dimension=c[0],dropout=c[1],lr=c[2],ndcg_val=v,seconds=t)); print('Busqueda',search[-1],flush=True)
    pd.DataFrame(search).to_csv(R/'busqueda.csv',index=False); c=configs[max(search,key=lambda x:x['ndcg_val'])['config']]; rows=[]; best=-1; final=None
    for seed in range(a.semillas):
        model,sc,v,hist,t=fit(*c,seed); row=dict(seed=seed,ndcg_val=v,seconds=t,parameters=sum(p.numel() for p in model.parameters()),**evaluate(sc,test)); rows.append(row); pd.DataFrame(rows).to_csv(R/'resultados_neuronal.csv',index=False); pd.DataFrame(hist).to_csv(R/f'historial_s{seed:02d}.csv',index=False)
        if v>best:
            best=v; final=sc.copy(); torch.save(dict(state_dict=model.state_dict(),config=c,dimensions=(nu,ni,uc.shape[1],ic.shape[1]),seed=seed),M/'neuronal_definitivo.pt'); np.save(M/'embeddings.npy',model.i.weight.detach().numpy()); np.save(M/'scores_neuronal.npy',final); save(row,R/'mejor_semilla.json')
        print('Final',seed+1,'/',a.semillas,row,flush=True)
    df=pd.DataFrame(rows); df.select_dtypes('number').drop(columns='seed').agg(['mean','std','min','max']).T.to_csv(R/'resumen_estadistico.csv'); allscores={'popularidad':popularity,'factorizacion':mf,'neuronal':final}; results=[]
    for name,sc in allscores.items():
        for k in (1,5,10,20): results.append(dict(modelo=name,K=k,grupo='todos',**evaluate(sc,test,k)))
        for label,mask in [('sin_historial',cold),('pocas', (mat.sum(1)>0)&(mat.sum(1)<=2)),('muchas',mat.sum(1)>2)]: results.append(dict(modelo=name,K=10,grupo=label,**evaluate(sc,test,10,mask)))
    results.extend(dict(modelo=n,K=10,grupo='sin_historial',**evaluate(s,test,10,cold)) for n,s in [('contenido',content)])
    tab=pd.DataFrame(results); tab.to_csv(R/'comparacion.csv',index=False)
    profiles=[]
    for uid in list(dict.fromkeys([*np.flatnonzero(cold)[:2],*np.flatnonzero(mat.sum(1)==1)[:2],int(mat.sum(1).argmax())])):
        s=final[uid].copy(); s[seen[uid]]=-np.inf; profiles.append(dict(usuario=int(u.UserID.iloc[uid]),preferencias=str(u.Preferences.iloc[uid]),historial=i.iloc[np.flatnonzero(seen[uid])].Name.tolist(),recomendaciones=i.iloc[np.argsort(-s)[:10]].Name.tolist()))
    save(profiles,R/'perfiles.json'); save(dict(usuarios=nu,destinos=ni,visitas=len(h),resenas=len(r),pares=len(e),densidad=len(e)/(nu*ni),particiones=e.particion.value_counts().to_dict(),escala_resenas=[float(r.Rating.min()),float(r.Rating.max())],escala_visitas=[float(h.ExperienceRating.min()),float(h.ExperienceRating.max())],usuarios_sin_historial=int(cold.sum()),usuarios_hasta_dos=int((mat.sum(1)<=2).sum())),R/'datos.json')
    for col in ['u','i']:
        plt.figure(); plt.plot(np.sort(e.groupby(col).size().to_numpy())[::-1]); plt.xlabel('Rango'); plt.ylabel('Interacciones'); plt.tight_layout(); plt.savefig(R/'figuras'/f'cola_{col}.png'); plt.close()
    for metric in ['precision','recall','ndcg','cobertura','concentracion_top10']:
        plt.figure();
        for name,g in tab[tab.grupo=='todos'].groupby('modelo'): plt.plot(g.K,g[metric],marker='o',label=name)
        plt.xlabel('K'); plt.ylabel(metric); plt.legend(); plt.tight_layout(); plt.savefig(R/'figuras'/f'{metric}.png'); plt.close()
    from sklearn.manifold import TSNE
    emb=np.load(M/'embeddings.npy'); xy=TSNE(n_components=2,random_state=42,perplexity=min(30,len(emb)-1)).fit_transform(emb); plt.figure(); plt.scatter(xy[:,0],xy[:,1],s=5,c=pd.factorize(i.Type)[0]); plt.tight_layout(); plt.savefig(R/'figuras/embeddings.png'); plt.close()
    print(tab.to_string(index=False)); print('RECOMENDACION FINALIZADA')
if __name__=='__main__': main()
