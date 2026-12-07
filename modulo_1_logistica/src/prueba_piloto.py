
from pathlib import Path
import time

import pandas as pd

from datos_modelos import CONFIG

from entrenamiento_redes import entrenar


BASE = Path(__file__).resolve().parents[1]

RESULTADOS = (
    BASE / "resultados" / "neuronales"
)

RESULTADOS.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    inicio = time.perf_counter()

    parametros = CONFIG[
        "entrenamiento"
    ].copy()

    parametros.update({
        "epocas_maximas": 10,
        "paciencia": 3,
        "batch_size": 128,
        "unidades_ocultas": 32,
        "capas": 1
    })

    resultados = []

    for arquitectura in ["MLP", "GRU"]:

        resultado = entrenar(
            arquitectura=arquitectura,
            ventana=28,
            semilla=42,
            parametros=parametros.copy(),
            nombre=f"piloto_{arquitectura.lower()}",
            verbose=True
        )

        resultados.append(resultado)

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        RESULTADOS / "resultados_piloto.csv",
        index=False
    )

    print("\n" + "=" * 70)

    print("COMPARACION DE PRUEBAS PILOTO")

    print("=" * 70)

    print(
        tabla.to_string(index=False)
    )

    print("\nESTIMACION DE TIEMPO")

    for resultado in resultados:

        tiempo = resultado["tiempo_s"]

        arquitectura = resultado["arquitectura"]

        estimacion = tiempo * 30

        print(
            arquitectura,
            "| 30 ejecuciones equivalentes al piloto:",
            round(estimacion / 60, 2),
            "minutos"
        )

    estimacion_total = sum(
        r["tiempo_s"] * 30
        for r in resultados
    )

    print(
        "Total estimado:",
        round(estimacion_total / 60, 2),
        "minutos"
    )

    print(
        "Tiempo real del piloto:",
        round(time.perf_counter() - inicio, 2),
        "segundos"
    )

    print("\nPRUEBAS PILOTO FINALIZADAS")


if __name__ == "__main__":

    main()
