from pathlib import Path
import json, re, html
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent; I=B/'informe'; F=I/'figuras'; F.mkdir(exist_ok=True)
L=B/'modulo_1_logistica'; V=B/'modulo_2_seguridad_vial'; T=B/'modulo_3_recomendacion'
parts=['<h2>Apéndice experimental: arquitecturas y aprendizaje</h2>']
def fig(name,title):
 plt.tight_layout(); plt.savefig(F/(name+'.png'),dpi=150); plt.close(); parts.append(f'<figure><img src="figuras/{name}.png" alt="{title}"><figcaption>{title}. Fuente: resultados propios.</figcaption></figure>')
for name,p,x,a,b in [('MLP',L/'resultados/experimentos/mlp_definitivo_historial.csv','epoca','loss_train','loss_val'),('GRU',L/'resultados/experimentos/gru_definitivo_historial.csv','epoca','loss_train','loss_val'),('CNN',V/'resultados/entrenamiento/final_cnn_23_historial.csv','epoch','train_loss','val_loss'),('MobileNet',V/'resultados/entrenamiento/final_transfer_24_historial.csv','epoch','train_loss','val_loss'),('Recomendador',T/'resultados/historial_s09.csv','epoca','loss_train','ndcg_val')]:
 d=pd.read_csv(p); f,ax=plt.subplots(figsize=(8,4)); ax.plot(d[x],d[a],label='Entrenamiento'); ax.set_xlabel('Época'); ax.set_ylabel('Pérdida'); ax.legend(loc='upper left'); ax2=ax.twinx() if name=='Recomendador' else ax; ax2.plot(d[x],d[b],label='NDCG validación' if name=='Recomendador' else 'Validación',linestyle='--'); ax2.legend(loc='upper right'); fig('aprendizaje_'+name,'Curvas de '+name)
for name,p,g,m in [('Logística',L/'resultados/experimentos/resultados_completos.csv','arquitectura','test_MAE'),('Seguridad',V/'resultados/entrenamiento/resultados_completos.csv','arch','macro_f1')]:
 d=pd.read_csv(p); groups=list(d.groupby(g)); plt.figure(figsize=(7,4)); plt.boxplot([v[m] for _,v in groups]); plt.xticks(range(1,len(groups)+1),[k for k,_ in groups]); plt.ylabel(m); fig('variabilidad_'+name,'Variabilidad entre semillas: '+name)
d=pd.read_csv(T/'resultados/resultados_neuronal.csv'); cols=[c for c in d if 'ndcg' in c.lower() and 'val' not in c.lower()]; print('Columnas NDCG:',cols)
if cols:
 plt.figure(figsize=(6,4)); plt.boxplot(d[cols[0]].dropna()); plt.ylabel(cols[0]); fig('variabilidad_recomendacion','Variabilidad del recomendador')
for name,steps in [('MLP',['Historial 56 + calendario 270 + ruta 6','Densa 64 · ReLU','Densa 32 · ReLU','Dos cabezas 30 · Softplus']),('GRU',['Historial 28 × 1','GRU 64 + calendario 270 + ruta 6','Densas 128 y 64 · ReLU','Dos cabezas 30 · Softplus']),('CNN',['RGB 96 × 96','Tres bloques Conv · BN · ReLU · Pool','Pooling adaptativo · Dropout','5 logits']),('MobileNet',['RGB 96 × 96','Prefijo MobileNetV3 congelado','Último bloque ajustable · Pool','5 logits']),('Recomendador',['IDs + atributos one-hot','Embeddings y concatenación','Densa 64 · ReLU · Dropout','Logit · sigmoide'])]:
 f,ax=plt.subplots(figsize=(8,4)); ax.axis('off');
 for j,s in enumerate(steps):
  y=.88-j*.24; ax.text(.5,y,s,ha='center',va='center',bbox=dict(boxstyle='round',facecolor='#e6eef5',edgecolor='#15476a'),transform=ax.transAxes)
  if j<3: ax.annotate('',xy=(.5,y-.17),xytext=(.5,y-.06),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->'))
 fig('arquitectura_'+name,'Esquema funcional '+name)
parts.append('<p>La pérdida logística puede ser negativa porque la NLL de Poisson omite el término constante. En recomendación no se registró BCE de validación; NDCG no es una pérdida y se muestra en eje independiente. Los diagramas son esquemas funcionales, no trazas completas de tensores.</p>')
d=pd.read_csv(V/'resultados/evaluacion/ejemplos_gradcam.csv'); parts.append('<h2>Auditoría de ejemplos Grad-CAM</h2>'+pd.crosstab(d.real,d.real==d.pred).to_html()+'<p>Dos aciertos y dos errores por clase. Selección deliberadamente balanceada, no estimación de frecuencia de errores. Falta inspección visual y autorización de publicación de fotografías.</p>')
for p in [I/'informe_tecnico.html']:
 s=p.read_text(encoding='utf-8'); marker='<!-- COMPLEMENTO -->'; s=s.split(marker)[0].replace('</html>','')+marker+''.join(parts)+'</html>'
 count=[0]
 def num(m):
  count[0]+=1; return '<figcaption>Figura '+str(count[0])+'. '+re.sub(r'^Figura \d+\.\s*','',m.group(1))+'</figcaption>'
 s=re.sub(r'<figcaption>(.*?)</figcaption>',num,s,flags=re.S); p.write_text(s,encoding='utf-8'); print('Figuras numeradas:',count[0])
print('Complemento generado')
