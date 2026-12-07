# Transporte360 AI
Brayan Laverde Florez — UNAL Medellín, 2026-02.

[Blog público](https://bloodhoof131.github.io/trabajo_transporte_ai/) | [Informe](https://bloodhoof131.github.io/trabajo_transporte_ai/informe/informe_tecnico.html) | [Cacería](https://bloodhoof131.github.io/trabajo_transporte_ai/informe/caceria.html) | [Aplicación](https://trabajotransporteai-6wuizplxaafxjdn9dmc5em.streamlit.app/)

## Demostración reproducible desde repositorio clonado
```cmd
py main.py --modo demo
```
Consulta los resultados publicados de los tres módulos sin entrenar ni descargar los datos de origen. Esta demostración no es una prueba de inferencia neuronal completa. Verificación efectuada en un clon limpio utilizando el entorno virtual del mismo computador (0,22 s); no se ha comprobado instalación independiente en otra máquina.

## Aplicación pública
La aplicación pública incluye pronósticos logísticos retrospectivos y un clasificador de conducción experimental con Grad-CAM. El recomendador público muestra métricas reales y un ejemplo de contenido **sintético**, no predicciones del recomendador neuronal para usuarios reales. La versión local utiliza datos y modelos guardados que no se redistribuyen.

## Instalación Windows CMD
```cmd
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
py -m pip install -r requirements.txt
py -m streamlit run transporte360_app.py --runner.magicEnabled=false
```
La aplicación usa modelos guardados. MobileNet puede descargar pesos oficiales en el primer uso. No cargar checkpoints de fuentes desconocidas.

## Experimentos
Desde la raíz, con datos originales locales:
```cmd
py modulo_1_logistica/src/experimentos_finales.py
py ejecutar_seguridad_vial.py --semillas 30 --epocas 6
py ejecutar_recomendacion.py --semillas 30 --epocas 20
py evaluar_integracion.py
py generar_documentacion.py
```
La evaluación de seguridad necesita imágenes originales o caché local y ejemplos originales para Grad-CAM. Los experimentos completos requieren bastante más tiempo que la demostración rápida. No publicar datos originales ni caché. Licencias de derivados pendientes. Los videos aún están pendientes de incorporación. Los comandos de reentrenamiento requieren los datos locales y sus dependencias.
