
from pathlib import Path
import time
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from datos_modelos import (
    CONFIG,
    cargar_ventanas,
    obtener_claves_comunes,
    seleccionar_periodo,
    calcular_escalas,
    matriz_tabular
)

from metricas import evaluar


BASE = Path(__file__).resolve().parents[1]

RESULTADOS = (
    BASE / "resultados" / "tradicionales"
)

MODELOS = BASE / "modelos"

RESULTADOS.mkdir(parents=True, exist_ok=True)
MODELOS.mkdir(parents=True, exist_ok=True)

HORIZONTE = CONFIG["horizonte"]
CUANTIL = CONFIG["cuantil"]

ALPHAS = [0.1, 1.0, 10.0, 100.0]


def naive_estacional(historial):

    ultima_semana = historial[:, -7:]

    repeticiones = int(
        np.ceil(HORIZONTE / 7)
    )

    return np.tile(
        ultima_semana,
        (1, repeticiones)
    )[:, :HORIZONTE]


def ajustar_cuantil(
    y,
    pred,
    ruta_id,
    numero_rutas
):

    residuos = y - pred

    ajustes = np.zeros(
        (numero_rutas, HORIZONTE),
        dtype=np.float32
    )

    for ruta in range(numero_rutas):

        mascara = ruta_id == ruta

        if not mascara.any():

            raise ValueError(
                f"Ruta sin datos: {ruta}"
            )

        ajustes[ruta] = np.quantile(
            residuos[mascara],
            CUANTIL,
            axis=0
        )

    return ajustes


def predecir_cuantil(
    pred,
    ajustes,
    ruta_id
):

    return np.maximum(
        pred + ajustes[ruta_id],
        0
    )


def crear_ridge(alpha):

    return Pipeline([
        (
            "normalizacion",
            StandardScaler()
        ),
        (
            "regresion",
            Ridge(alpha=alpha, solver="svd")
        )
    ])


def main():

    inicio = time.perf_counter()

    comunes = obtener_claves_comunes()

    referencia = cargar_ventanas(28)

    rutas = referencia["rutas"]

    escalas = calcular_escalas(rutas)

    entrenamiento = seleccionar_periodo(
        referencia,
        "entrenamiento",
        comunes
    )

    validacion = seleccionar_periodo(
        referencia,
        "validacion",
        comunes
    )

    print("=" * 70)
    print("MODELOS TRADICIONALES")
    print("=" * 70)

    print("Rutas:", len(rutas))
    print("Horizonte:", HORIZONTE)
    print("Entrenamiento:", len(entrenamiento["y"]))
    print("Validacion comun:", len(validacion["y"]))

    resultados = []

    # =====================================
    # NAIVE ESTACIONAL
    # =====================================

    tiempo = time.perf_counter()

    pred_train = naive_estacional(
        entrenamiento["X_historial"]
    )

    pred_val = naive_estacional(
        validacion["X_historial"]
    )

    ajustes = ajustar_cuantil(
        entrenamiento["y"],
        pred_train,
        entrenamiento["ruta_id"],
        len(rutas)
    )

    p90 = predecir_cuantil(
        pred_val,
        ajustes,
        validacion["ruta_id"]
    )

    metricas = evaluar(
        validacion["y"],
        pred_val,
        escalas[validacion["ruta_id"]],
        p90,
        CUANTIL
    )

    resultados.append({
        "modelo": "Naive estacional",
        "ventana": 7,
        "alpha": None,
        "tiempo_s": time.perf_counter() - tiempo,
        **metricas
    })

    np.savez_compressed(
        MODELOS / "naive_estacional.npz",
        ajustes=ajustes,
        rutas=rutas
    )

    print("\nNAIVE ESTACIONAL")

    for nombre, valor in metricas.items():
        print(nombre, round(valor, 6))

    # =====================================
    # REGRESION RIDGE
    # =====================================

    mejor_mae = float("inf")
    mejor_config = None

    for ventana in CONFIG["ventanas"]:

        datos = cargar_ventanas(ventana)

        train = seleccionar_periodo(
            datos,
            "entrenamiento",
            comunes
        )

        val = seleccionar_periodo(
            datos,
            "validacion",
            comunes
        )

        X_train = matriz_tabular(train)
        X_val = matriz_tabular(val)

        for alpha in ALPHAS:

            tiempo = time.perf_counter()

            modelo = crear_ridge(alpha)

            modelo.fit(
                X_train,
                train["y"]
            )

            pred_train = np.maximum(
                modelo.predict(X_train),
                0
            )

            pred_val = np.maximum(
                modelo.predict(X_val),
                0
            )

            ajustes = ajustar_cuantil(
                train["y"],
                pred_train,
                train["ruta_id"],
                len(rutas)
            )

            p90 = predecir_cuantil(
                pred_val,
                ajustes,
                val["ruta_id"]
            )

            metricas = evaluar(
                val["y"],
                pred_val,
                escalas[val["ruta_id"]],
                p90,
                CUANTIL
            )

            resultado = {
                "modelo": "Ridge",
                "ventana": ventana,
                "alpha": alpha,
                "tiempo_s": (
                    time.perf_counter() - tiempo
                ),
                **metricas
            }

            resultados.append(resultado)

            print(
                f"Ridge | "
                f"Ventana={ventana} | "
                f"Alpha={alpha} | "
                f"MAE={metricas['MAE']:.4f} | "
                f"RMSE={metricas['RMSE']:.4f} | "
                f"MASE={metricas['MASE']:.4f} | "
                f"Tiempo={resultado['tiempo_s']:.2f}s",
                flush=True
            )

            if metricas["MAE"] < mejor_mae:

                mejor_mae = metricas["MAE"]

                mejor_config = {
                    "ventana": ventana,
                    "alpha": alpha,
                    "metricas_validacion": metricas
                }

                joblib.dump(
                    {
                        "modelo": modelo,
                        "ajustes_cuantil": ajustes,
                        "ventana": ventana,
                        "alpha": alpha,
                        "rutas": rutas
                    },
                    MODELOS / "ridge.joblib"
                )

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        RESULTADOS / "busqueda_validacion.csv",
        index=False
    )

    with open(
        RESULTADOS / "mejor_ridge.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            mejor_config,
            archivo,
            indent=4
        )

    print("\n" + "=" * 70)
    print("RESULTADOS DE VALIDACION")
    print("=" * 70)

    print(
        tabla.sort_values("MAE")
        .to_string(index=False)
    )

    print("\nMEJOR CONFIGURACION RIDGE")

    print(
        json.dumps(
            mejor_config,
            indent=4
        )
    )

    print("\nModelos ajustados:", len(tabla))

    print(
        "Tiempo total:",
        round(time.perf_counter() - inicio, 2),
        "segundos"
    )

    print(
        "MODELOS TRADICIONALES "
        "GENERADOS CORRECTAMENTE"
    )


if __name__ == "__main__":
    main()
