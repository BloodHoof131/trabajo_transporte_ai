from pathlib import Path
import sys,json,math
import numpy as np,pandas as pd,torch,joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
B=Path(__file__).resolve().parent
L=B/'modulo_1_logistica'; V=B/'modulo_2_seguridad_vial'; T=B/'modulo_3_recomendacion'
sys.path.insert(0,str(L/'src'))
from datos_modelos import cargar_ventanas,obtener_claves_comunes,seleccionar_periodo,calcular_escalas,matriz_tabular
from entrenamiento_redes import crear_dataset,predecir
from redes_neuronales import RedLogistica
from metricas import evaluar
from modelos_tradicionales import naive_estacional,predecir_cuantil
import ejecutar_seguridad_vial as sv

def out(m):
 p=m/'resultados/evaluacion'; p.mkdir(parents=True,exist_ok=True); return p

def logistics():
 p=out(L); common=obtener_claves_comunes(); rows=[]; forecasts=[]
 ridge=joblib.load(L/'modelos/ridge.joblib'); naive=np.load(L/'modelos/naive_estacional.npz')
 for name in ['naive','ridge','mlp','gru']:
  ck=torch.load(L/f'modelos/{name}_definitivo.pt',map_location='cpu',weights_only=False) if name in ['mlp','gru'] else None
  w=ck['argumentos_modelo']['ventana'] if ck else ridge['ventana'] if name=='ridge' else 56
  d=seleccionar_periodo(cargar_ventanas(w),'prueba',common); y=d['y']; ids=d['ruta_id']; routes=d['rutas']; scales=calcular_escalas(routes)
  if ck:
   model=RedLogistica(**ck['argumentos_modelo']); model.load_state_dict(ck['state_dict']); a,q=predecir(model,crear_dataset(d,np.asarray(ck['escalas'],dtype=np.float32)))
  else:
   a=naive_estacional(d['X_historial']) if name=='naive' else np.maximum(0,ridge['modelo'].predict(matriz_tabular(d)))
   q=predecir_cuantil(a,naive['ajustes'] if name=='naive' else ridge['ajustes_cuantil'],ids)
  for route in ['todas',*routes]:
   mask=np.ones(len(y),bool) if route=='todas' else routes[ids]==route
   for label,s in [('total',slice(None)),('1-7',slice(0,7)),('8-14',slice(7,14)),('15-30',slice(14,30))]:
    rows.append(dict(modelo=name,ruta=route,horizonte=label,**evaluar(y[mask,s],a[mask,s],scales[ids[mask]],q[mask,s])))
  for j in range(len(y)):
   for h in range(30): forecasts.append((name,routes[ids[j]],d['fecha_origen'][j],h+1,float(y[j,h]),float(a[j,h]),float(q[j,h])))
 f=pd.DataFrame(forecasts,columns=['modelo','ruta','origen','horizonte','real','puntual','p90']); f.to_csv(p/'pronosticos.csv.gz',index=False); pd.DataFrame(rows).to_csv(p/'metricas.csv',index=False)
 cfg=L/'operacion.json'
 if not cfg.exists(): cfg.write_text(json.dumps(dict(capacidad=40,ocupacion=.8,horas_operacion=16,horas_conductor=8,ausentismo=.1,costo_faltante=30000,costo_vehiculo_dia=300000,ciclo_horas={str(r):v for r,v in zip(routes,[3,3,6,8,4,9])},nota='Supuestos ilustrativos, no capacidades ni jornadas legales verificadas'),indent=2),encoding='utf-8')
 c=json.loads(cfg.read_text()); g=f.copy(); g['fecha']=pd.to_datetime(g.origen)+pd.to_timedelta(g.horizonte,unit='D'); g=g.sort_values('horizonte').drop_duplicates(['modelo','ruta','fecha']); res=[]
 for (m,r),z in g.groupby(['modelo','ruta']):
  turns=max(1,int(c['horas_operacion']/c['ciclo_horas'][r])); cap=c['capacidad']*c['ocupacion']; actual=np.ceil(z.real/cap/turns)
  for mode in ['puntual','p90']:
   for factor in [.9,1,1.1]:
    dep=np.ceil(z[mode]*factor/cap); fleet=np.ceil(dep/turns); drivers=np.ceil(dep*c['ciclo_horas'][r]/c['horas_conductor']/(1-c['ausentismo'])); miss=np.maximum(z.real-fleet*turns*cap,0); excess=np.maximum(fleet-actual,0)
    res.append(dict(modelo=m,ruta=r,modo=mode,factor=factor,vehiculos_dia=fleet.sum(),conductores_dia=drivers.sum(),sin_atender=miss.sum(),sobrantes=excess.sum(),costo=miss.sum()*c['costo_faltante']+excess.sum()*c['costo_vehiculo_dia']))
 pd.DataFrame(res).to_csv(p/'operacion.csv',index=False)
 print(pd.DataFrame(rows).query("ruta=='todas' and horizonte=='total'").to_string(index=False))

def safety():
 p=out(V); d=sv.prepare(); x,features=sv.cache(d); y=d.clase_id.to_numpy(); val=np.flatnonzero(d.particion=='validacion'); test=np.flatnonzero(d.particion=='prueba'); rows=[]
 trunk=sv.mobilenet_v3_small(weights=sv.MobileNet_V3_Small_Weights.DEFAULT).eval(); baseline=joblib.load(V/'modelos/logistica_imagenes.joblib')
 for name in ['baseline','cnn','transfer']:
  if name!='baseline':
   ck=torch.load(V/f'modelos/{name}_definitivo.pt',map_location='cpu',weights_only=False); c=ck['cfg']; model=sv.CNN(c['width'],c['drop']) if name=='cnn' else sv.Transfer(c['drop'],pretrained=False); model.load_state_dict(ck['state_dict']); model.eval()
  def pred(idx):
   pp=[]
   with torch.no_grad():
    for j in range(0,len(idx),128):
     k=idx[j:j+128]; a=torch.from_numpy(features[k]).float()
     if name=='baseline': z=baseline.predict_proba(trunk.features[-1](a).mean((2,3)).numpy())
     else: z=model(sv.normalize(torch.from_numpy(x[k])) if name=='cnn' else a).softmax(1).numpy()
     pp.append(z)
   return np.concatenate(pp)
  pv,pt=pred(val),pred(test); np.savez_compressed(p/f'{name}_pred.npz',y=y[test],p=pt)
  cm=confusion_matrix(y[test],pt.argmax(1),labels=range(5)); pd.DataFrame(cm,index=sv.CL,columns=sv.CL).to_csv(p/f'confusion_{name}.csv'); fig,ax=plt.subplots(); ax.imshow(cm); ax.set_xticks(range(5),sv.CL,rotation=35,ha='right'); ax.set_yticks(range(5),sv.CL); ax.set_xlabel('Predicción'); ax.set_ylabel('Real');
  for i in range(5):
   for j in range(5): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
  fig.tight_layout(); fig.savefig(p/f'confusion_{name}.png',dpi=150); plt.close(fig)
  risk=[0,2,3]
  def errors(idx,pr,t):
   actual=np.isin(y[idx],risk); alarm=pr[:,risk].sum(1)>=t; return float((alarm&~actual).mean()*1000),float((~alarm&actual).mean()*1000)
  thresholds=np.linspace(0,1,101); best=min(thresholds,key=lambda t:sum(a*b for a,b in zip(errors(val,pv,t),[1,5])))
  for t in thresholds:
   fa,miss=errors(test,pt,t); rows.append(dict(modelo=name,umbral=t,seleccionado=bool(t==best),falsas_por_1000=fa,omitidas_por_1000=miss))
  if name=='transfer':
   predclass=pt.argmax(1); selected=np.concatenate([np.flatnonzero((y[test]==c)&((predclass==y[test])==correcto))[:2] for correcto in (True,False) for c in range(5)]); records=[]
   for n,j in enumerate(selected):
    k=test[j]; a=torch.from_numpy(features[k:k+1]).float(); fmap=model.features(a).detach().requires_grad_(True); logits=model.head(fmap); cl=int(predclass[j]); grad=torch.autograd.grad(logits[0,cl],fmap)[0]; cam=(grad.mean((2,3),keepdim=True)*fmap).sum(1).relu().detach().numpy()[0]; cam/=max(cam.max(),1e-9); fig,ax=plt.subplots(1,2); im=x[k].transpose(1,2,0); ax[0].imshow(im); ax[1].imshow(im); ax[1].imshow(cam,cmap='jet',alpha=.45,extent=(0,96,96,0));
    for a0 in ax:a0.axis('off')
    fig.suptitle(f'Real: {sv.CL[y[k]]} / Pred: {sv.CL[cl]}'); fig.savefig(p/f'gradcam_{n:02d}.png',dpi=120); plt.close(fig); records.append(dict(archivo=d.iloc[k].archivo,real=sv.CL[y[k]],pred=sv.CL[cl],figura=f'gradcam_{n:02d}.png'))
   pd.DataFrame(records).to_csv(p/'ejemplos_gradcam.csv',index=False)
 pd.DataFrame(rows).to_csv(p/'umbrales.csv',index=False); print(pd.DataFrame(rows).query('seleccionado').to_string(index=False))

def recommendation():
 p=out(T); u=pd.read_csv(T/'datos/procesados/usuarios.csv'); i=pd.read_csv(T/'datos/procesados/destinos.csv'); e=pd.read_csv(T/'datos/procesados/interacciones.csv'); s=np.load(T/'modelos/scores_neuronal.npy'); assert s.shape==(len(u),len(i)); train=e[e.particion=='entrenamiento']; pop=np.bincount(train.i,minlength=len(i)); typ=i.Type.astype(str).str.lower(); pref=u.Preferences.fillna('').astype(str).str.lower(); choices=[]
 for j in range(len(i)):
  eligible=pref.map(lambda v:typ.iloc[j] in [a.strip() for a in v.split(',')]).to_numpy(copy=True); eligible[train.loc[train.i==j,'u'].to_numpy(dtype=int)]=False; choices.append((int(eligible.sum()),int(pop[j]),j))
 n,_,j=max(choices); pd.DataFrame([dict(destino=i.iloc[j].Name,tipo=i.iloc[j].Type,segmento=n,tasa_supuesta=t,conversiones_esperadas=n*t) for t in [.01,.03,.05]]).to_csv(p/'campana.csv',index=False); print(pd.read_csv(p/'campana.csv').to_string(index=False))

if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser(); a.add_argument('--modulo',choices=['todos','logistica','seguridad','recomendacion'],default='todos'); args=a.parse_args(); failed=[]
 for name,fn in [('logistica',logistics),('seguridad',safety),('recomendacion',recommendation)]:
  if args.modulo not in ['todos',name]:continue
  try: print('\n====',name,'====',flush=True); fn()
  except Exception:
   import traceback; traceback.print_exc(); failed.append(name)
 print('Modulos con errores:',failed); sys.exit(bool(failed))
