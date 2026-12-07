# Transporte360 AI
Brayan Laverde Florez — UNAL Medellín, 2026-02.

[Informe](informe/informe_tecnico.html) | [Cacería](informe/caceria.html)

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
La evaluación de seguridad necesita imágenes originales o caché local y ejemplos originales para Grad-CAM. Los experimentos completos superan dos minutos; falta verificar demostraciones rápidas y clon limpio. No publicar datos originales ni caché. Licencias de derivados pendientes. La aplicación local no equivale a despliegue público. Videos pendientes.
