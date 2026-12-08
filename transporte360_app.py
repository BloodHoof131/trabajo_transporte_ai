from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import torch
import joblib
from PIL import Image, ImageOps
import ejecutar_seguridad_vial as sv
B=Path(__file__).resolve().parent
L=B/'modulo_1_logistica'; V=B/'modulo_2_seguridad_vial'; T=B/'modulo_3_recomendacion'
st.set_page_config(page_title='Transporte360 AI',page_icon='🚌',layout='wide')
@st.cache_data
def csv(path): return pd.read_csv(path)
@st.cache_resource
def vision():
    trunk=sv.mobilenet_v3_small(weights=sv.MobileNet_V3_Small_Weights.DEFAULT).eval()
    ck=torch.load(V/'modelos/transfer_definitivo.pt',map_location='cpu',weights_only=False)
    model=sv.Transfer(ck['cfg']['drop'],pretrained=False); model.load_state_dict(ck['state_dict']); model.eval()
    return trunk,model,joblib.load(V/'modelos/logistica_imagenes.joblib')
@st.cache_data
def scores(): return np.load(T/'modelos/scores_neuronal.npy')
ROUTES={'05001-05440':'Medellín – Marinilla','05001-05615':'Medellín – Rionegro','13001-08001':'Cartagena – Barranquilla','50001-11001':'Villavicencio – Bogotá','66001-63001':'Pereira – Armenia','73001-11001':'Ibagué – Bogotá'}
LABELS=['Otras actividades','Conducción segura','Hablando por teléfono','Escribiendo en teléfono','Girando']
st.title('Transporte360 AI')
st.caption('Universidad Nacional de Colombia · Prototipo académico · Modelos entrenados, sin reentrenamiento')
page=st.sidebar.radio('Módulo',['Planificación logística','Seguridad vial','Recomendación turística'])
if page=='Planificación logística':
    st.header('Demanda y operación')
    f=csv(L/'resultados/evaluacion/pronosticos.csv.gz'); c=json.loads((L/'operacion.json').read_text())
    a,b=st.columns(2); route=a.selectbox('Ruta',list(ROUTES),format_func=ROUTES.get); model=b.selectbox('Modelo',['gru','mlp','ridge','naive'])
    z=f[(f.ruta==route)&(f.modelo==model)]; origin=st.selectbox('Fecha de origen histórica',sorted(z.origen.unique(),reverse=True)); z=z[z.origen==origin].sort_values('horizonte').copy()
    z['fecha']=pd.to_datetime(z.origen)+pd.to_timedelta(z.horizonte,unit='D'); st.caption('Evaluación retrospectiva de prueba 2025. P90 es un límite superior estimado, no un intervalo bilateral ni un pronóstico de hoy.')
    st.line_chart(z.set_index('fecha')[['real','puntual','p90']]); a,b,c0=st.columns(3); cap=a.number_input('Capacidad por vehículo',1,100,int(c['capacidad'])); occ=b.slider('Ocupación objetivo',.1,1.,float(c['ocupacion']),.05); cycle=c0.number_input('Horas por ciclo',.5,24.,float(c['ciclo_horas'][route]),.5)
    a,b,c0=st.columns(3); hours=a.number_input('Horas de operación',1.,24.,float(c['horas_operacion'])); shift=b.number_input('Horas por conductor',1.,16.,float(c['horas_conductor'])); mode=c0.radio('Demanda de diseño',['puntual','p90']); absent=st.slider('Ausentismo',0.,.5,float(c['ausentismo']),.05)
    turns=int(hours//cycle)
    if turns<1: st.error('No cabe un ciclo completo en la jornada operativa.'); st.stop()
    dep=np.ceil(z[mode]/(cap*occ)); z['vehículos']=np.ceil(dep/turns).astype(int); z['conductores']=np.ceil(dep*cycle/shift/(1-absent)).astype(int); z['sin atender']=np.maximum(z.real-z['vehículos']*turns*cap*occ,0)
    a,b,c0=st.columns(3); a.metric('Flota máxima diaria',int(z['vehículos'].max())); b.metric('Conductores máximos diarios',int(z['conductores'].max())); c0.metric('Vehículos-día',int(z['vehículos'].sum())); st.dataframe(z[['fecha','puntual','p90','vehículos','conductores','sin atender']],hide_index=True); st.caption('Supuestos ilustrativos; no constituyen una programación legal de turnos ni una capacidad homologada.')
    st.dataframe(csv(L/'resultados/evaluacion/metricas.csv').query("ruta == @route and horizonte == 'total'"),hide_index=True)
elif page=='Seguridad vial':
    st.header('Clasificación de conducción'); st.warning('Prototipo experimental. No usar para decisiones de seguridad reales.')
    method=st.radio('Modelo',['MobileNet','Regresión logística']); threshold=st.slider('Umbral de alerta',0.,1.,.22 if method=='MobileNet' else .19,.01,key=method); upload=st.file_uploader('Imagen del conductor',type=['jpg','jpeg','png'])
    if upload:
        im=ImageOps.exif_transpose(Image.open(upload)).convert('RGB').resize((96,96),Image.Resampling.BILINEAR); x=sv.normalize(torch.from_numpy(np.array(im).transpose(2,0,1)[None])); trunk,model,baseline=vision()
        with torch.no_grad(): feat=trunk.features[:-1](x).half().float()
        fmap=model.features(feat).detach().requires_grad_(True); logits=model.head(fmap)
        if method=='MobileNet': p=logits.softmax(1).detach().numpy()[0]
        else:
            with torch.no_grad(): p=baseline.predict_proba(trunk.features[-1](feat).mean((2,3)).numpy())[0]
        cl=int(p.argmax()); risk=float(p[[0,2,3]].sum()); st.subheader(LABELS[cl])
        a,b=st.columns(2)
        a.metric('Confianza de clase principal (sin calibrar)',f'{float(p[cl]):.1%}')
        b.metric('Suma de probabilidades de clases de riesgo',f'{risk:.1%}')
        if risk>=threshold: st.error('Alerta experimental según el umbral seleccionado')
        else: st.info('Sin alerta según el umbral seleccionado')
        if cl==1 and risk>=threshold:
            st.warning('La clase individual más probable es conducción segura, pero la suma de tres clases de riesgo supera el umbral. Son dos reglas diferentes; ninguna es una medida calibrada del peligro real.')
        st.caption('Regla de riesgo: otras actividades + hablar por teléfono + escribir en teléfono. Girar no se incluye en esta alerta. Las probabilidades del modelo no están calibradas para uso operativo.')
        st.bar_chart(pd.DataFrame({'clase':LABELS,'probabilidad':p}).set_index('clase'))
        if method=='MobileNet':
            import matplotlib.pyplot as plt
            grad=torch.autograd.grad(logits[0,cl],fmap)[0]; cam=(grad.mean((2,3),keepdim=True)*fmap).sum(1).relu().detach().numpy()[0]; cam/=max(float(cam.max()),1e-9); fig,ax=plt.subplots(1,2); ax[0].imshow(im); ax[1].imshow(im); ax[1].imshow(cam,cmap='jet',alpha=.45,extent=(0,96,96,0)); ax[0].set_title('Entrada'); ax[1].set_title('Grad-CAM'); [a.axis('off') for a in ax]; st.pyplot(fig); plt.close(fig); st.caption('Mapa de baja resolución espacial; no demuestra causalidad.')
        else: st.image(im,caption='Entrada'); st.caption('Grad-CAM disponible para MobileNet, no para esta regresión logística.')
    st.dataframe(csv(V/'resultados/evaluacion/umbrales.csv').query('seleccionado == True'),hide_index=True)
else:
    archivos_privados=[
        T/'datos/procesados/usuarios.csv',
        T/'datos/procesados/destinos.csv',
        T/'datos/procesados/interacciones.csv',
        T/'modelos/scores_neuronal.npy',
        T/'resultados/evaluacion/campana.csv',
    ]
    if not all(archivo.is_file() for archivo in archivos_privados):
        st.header('Recomendación turística · demostración pública')
        st.info('Esta versión pública muestra resultados agregados reales de los experimentos y una demostración sintética de la lógica de recomendación. No utiliza el modelo neuronal para recomendar a personas reales. La versión local conserva el modelo entrenado y los datos originales.')
        comp=csv(T/'resultados/comparacion.csv')
        opciones={'Popularidad':'popularidad','Factorización':'factorizacion','Red neuronal':'neuronal'}
        a,b=st.columns(2)
        elegido=a.selectbox('Modelo evaluado',list(opciones))
        k=b.select_slider('Número de recomendaciones (K)',options=[1,5,10,20],value=10)
        grupo='todos'
        subset=comp[(comp.modelo==opciones[elegido])&(comp.K==k)&(comp.grupo==grupo)]
        if not subset.empty:
            met=subset.iloc[0]
            aa,bb,cc,dd=st.columns(4)
            aa.metric(f'Precision@{k}',f'{met.precision:.5f}')
            bb.metric(f'Recall@{k}',f'{met.recall:.5f}')
            cc.metric(f'NDCG@{k}',f'{met.ndcg:.5f}')
            dd.metric('Cobertura del catálogo',f'{met.cobertura:.1%}')
            st.caption(f'Evaluación histórica offline, {int(met.usuarios)} usuarios de prueba. Concentración del 10 % superior de destinos: {met.concentracion_top10:.1%}. Métricas por identificador de destino, no por nombre único.')
        st.subheader('Comparación experimental real')
        tabla=comp[(comp.K==k)&(comp.grupo=='todos')][['modelo','precision','recall','ndcg','cobertura','concentracion_top10']].copy()
        st.dataframe(tabla,hide_index=True,use_container_width=True)
        st.bar_chart(tabla.set_index('modelo')[['ndcg']])
        st.caption('Los valores de precisión y NDCG son bajos: el conjunto es extremadamente disperso (1.998 pares usuario-destino sobre 999 × 1.000 posibilidades).')
        st.subheader('Ejemplo interactivo con catálogo sintético')
        st.warning('Los destinos y perfiles de esta sección son inventados exclusivamente para ilustrar el algoritmo de contenido. No son datos de Kaggle, recomendaciones neuronales ni resultados del conjunto de prueba.')
        catalogo=pd.DataFrame([
            {'destino':'Ejemplo 01','tipo':'Playa','popularidad_sintetica':8},
            {'destino':'Ejemplo 02','tipo':'Montaña','popularidad_sintetica':5},
            {'destino':'Ejemplo 03','tipo':'Historia','popularidad_sintetica':6},
            {'destino':'Ejemplo 04','tipo':'Naturaleza','popularidad_sintetica':7},
            {'destino':'Ejemplo 05','tipo':'Playa','popularidad_sintetica':3},
            {'destino':'Ejemplo 06','tipo':'Historia','popularidad_sintetica':9},
            {'destino':'Ejemplo 07','tipo':'Montaña','popularidad_sintetica':4},
            {'destino':'Ejemplo 08','tipo':'Naturaleza','popularidad_sintetica':2},
        ])
        preferencia=st.selectbox('Preferencia del perfil ficticio',sorted(catalogo.tipo.unique()))
        n=st.slider('Cantidad de ejemplos sintéticos',1,5,3)
        catalogo['puntuacion_ilustrativa']=2*(catalogo.tipo==preferencia).astype(float)+catalogo.popularidad_sintetica/10
        top=catalogo.sort_values('puntuacion_ilustrativa',ascending=False,kind='stable').head(n)
        st.dataframe(top[['destino','tipo','puntuacion_ilustrativa']],hide_index=True,use_container_width=True)
        st.caption('Fórmula ilustrativa: 2 × coincidencia de tipo + popularidad ficticia/10. Los resultados no se pueden interpretar como estimaciones de comportamiento turístico.')
    else:
        st.header('Destinos turísticos'); u=csv(T/'datos/procesados/usuarios.csv'); i=csv(T/'datos/procesados/destinos.csv'); e=csv(T/'datos/procesados/interacciones.csv'); train=e[e.particion=='entrenamiento']; pop=np.bincount(train.i,minlength=len(i)); s=scores(); assert s.shape==(len(u),len(i))
        existing=st.radio('Perfil',['Existente','Nuevo'])=='Existente'; k=st.slider('Número de destinos',1,20,5); types=sorted(i.Type.dropna().unique()); history=[]
        if existing:
            uid=st.selectbox('Usuario',u.UserID.tolist()); idx=int(np.flatnonzero(u.UserID.to_numpy()==uid)[0]); history=train.loc[train.u==idx,'i'].astype(int).tolist(); st.write('Preferencias registradas:',u.iloc[idx].Preferences); st.write('Historial de entrenamiento:',i.iloc[history].Name.tolist()); score=s[idx].copy(); prefs=st.multiselect('Preferencias adicionales (filtro opcional)',types)
        else:
            prefs=st.multiselect('Preferencias',types); score=2*i.Type.isin(prefs).to_numpy(dtype=float)+pop/(max(pop.max(),1)+1); st.caption('Perfil nuevo: estrategia de contenido y popularidad, no inferencia de embedding nuevo.')
        key=lambda row:(str(row.Name).strip().casefold(),str(row.State).strip().casefold())
        seen={key(i.iloc[j]) for j in history}; rows=[]
        for j in np.argsort(-score,kind='stable'):
            row=i.iloc[j]; name=key(row)
            if name in seen or (prefs and row.Type not in prefs): continue
            seen.add(name); rows.append(row[['Name','State','Type','BestTimeToVisit']].to_dict())
            if len(rows)>=k: break
        st.dataframe(pd.DataFrame(rows),hide_index=True); st.caption(f'{len(rows)} destinos únicos por nombre y estado. El catálogo puede contener menos lugares distintos que K; las métricas originales se calcularon por ID.'); st.subheader('Campaña ilustrativa'); st.dataframe(csv(T/'resultados/evaluacion/campana.csv'),hide_index=True)
st.sidebar.markdown("### Documentación")

st.sidebar.markdown(
    "[Blog del proyecto](https://bloodhoof131.github.io/trabajo_transporte_ai/)"
)

st.sidebar.markdown(
    "[Informe técnico](https://bloodhoof131.github.io/trabajo_transporte_ai/informe/informe_tecnico.html)"
)

st.sidebar.markdown(
    "[Repositorio GitHub](https://github.com/BloodHoof131/trabajo_transporte_ai)"
)

st.sidebar.markdown("### Videos del proyecto")
st.sidebar.markdown("[Video de presentación individual](https://drive.google.com/file/d/1e0ORsu6gAz8MMBusOFwlR193GNAyGKPA/view?usp=drive_link)")
st.sidebar.markdown("[Video promocional](https://drive.google.com/file/d/197iktwht7kTjOFHfjgLIWDTelLbLvx1h/view?usp=drive_link)")
