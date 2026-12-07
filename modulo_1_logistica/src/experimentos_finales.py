
from pathlib import Path
import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch

from datos_modelos import (
    CONFIG,
    cargar_ventanas,
    obtener_claves_comunes,
    seleccionar_periodo,
    calcular_escalas
)

from entrenamiento_redes import (
    entrenar,
    crear_dataset,
    predecir
)

from redes_neuronales import RedLogistica

from metricas import evaluar


BASE = Path(__file__).resolve().parents[1]

MODELOS = BASE / "modelos"

NEURONALES = BASE / "resultados" / "neuronales"

RESULTADOS = BASE / "resultados" / "experimentos"

RESULTADOS.mkdir(parents=True, exist_ok=True)

METRICAS = [
    "MAE",
    "RMSE",
    "MASE",
    "Pinball",
    "Cobertura"
]


def leer_json(ruta):

    with open(ruta, encoding="utf-8") as archivo:

        return json.load(archivo)


def guardar_json(ruta, contenido):

    temporal = ruta.with_suffix(".tmp")

    with open(
        temporal,
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            contenido,
            archivo,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    temporal.replace(ruta)


def cargar_configuracion(arquitectura):

    archivo = (
        NEURONALES
        / f"mejor_{arquitectura.lower()}.json"
    )

    return leer_json(archivo)["configuracion"]


def evaluar_modelo_guardado(nombre, ventana):

    archivo = MODELOS / f"{nombre}.pt"

    checkpoint = torch.load(
        archivo,
        map_location="cpu",
        weights_only=False
    )

    modelo = RedLogistica(
        **checkpoint["argumentos_modelo"]
    )

    modelo.load_state_dict(
        checkpoint["state_dict"]
    )

    modelo.eval()

    datos = cargar_ventanas(ventana)

    comunes = obtener_claves_comunes()

    prueba = seleccionar_periodo(
        datos,
        "prueba",
        comunes
    )

    escalas = np.asarray(
        checkpoint["escalas"],
        dtype=np.float32
    )

    dataset = crear_dataset(
        prueba,
        escalas
    )

    inicio = time.perf_counter()

    predicciones, cuantiles = predecir(
        modelo,
        dataset
    )

    tiempo_inferencia = (
        time.perf_counter() - inicio
    )

    escalas_mase = calcular_escalas(
        datos["rutas"]
    )

    metricas = evaluar(
        prueba["y"],
        predicciones,
        escalas_mase[prueba["ruta_id"]],
        cuantiles,
        CONFIG["cuantil"]
    )

    assert predicciones.shape == prueba["y"].shape

    assert cuantiles.shape == prueba["y"].shape

    assert np.isfinite(predicciones).all()

    assert np.isfinite(cuantiles).all()

    assert (predicciones >= 0).all()

    assert (cuantiles >= 0).all()

    return {
        **{
            f"test_{clave}": float(valor)
            for clave, valor in metricas.items()
        },
        "tiempo_inferencia_s": tiempo_inferencia,
        "ventanas_prueba": len(prueba["y"])
    }


def ejecutar_semilla(
    arquitectura,
    configuracion,
    semilla
):

    nombre = (
        f"final_{arquitectura.lower()}"
        f"_s{semilla:02d}"
    )

    archivo_resultado = (
        RESULTADOS / f"{nombre}.json"
    )

    archivo_modelo = (
        MODELOS / f"{nombre}.pt"
    )

    archivo_historial = (
        NEURONALES / f"{nombre}_historial.csv"
    )

    identificador = {
        "arquitectura": arquitectura,
        "ventana": configuracion["ventana"],
        "parametros": configuracion["parametros"],
        "semilla": semilla
    }

    if (
        archivo_resultado.exists()
        and archivo_modelo.exists()
        and archivo_historial.exists()
    ):

        guardado = leer_json(
            archivo_resultado
        )

        if (
            guardado["identificador"]
            == identificador
        ):

            print(
                nombre,
                "| Resultado reutilizado",
                flush=True
            )

            return guardado["resultado"]

    resultado = entrenar(
        arquitectura=arquitectura,
        ventana=configuracion["ventana"],
        semilla=semilla,
        parametros=configuracion["parametros"].copy(),
        nombre=nombre,
        verbose=False
    )

    # La evaluacion de prueba no interviene
    # en el entrenamiento ni en la seleccion.

    metricas_prueba = evaluar_modelo_guardado(
        nombre,
        configuracion["ventana"]
    )

    resultado.update(metricas_prueba)

    guardar_json(
        archivo_resultado,
        {
            "identificador": identificador,
            "resultado": resultado
        }
    )

    print(
        f"{nombre} | "
        f"MAE val={resultado['MAE']:.4f} | "
        f"MAE test={resultado['test_MAE']:.4f} | "
        f"RMSE test={resultado['test_RMSE']:.4f} | "
        f"Tiempo={resultado['tiempo_s']:.2f}s",
        flush=True
    )

    return resultado


def resumir_resultados(tabla):

    filas = []

    for arquitectura, grupo in tabla.groupby(
        "arquitectura"
    ):

        columnas = [
            f"test_{metrica}"
            for metrica in METRICAS
        ]

        columnas.extend([
            "tiempo_s",
            "tiempo_inferencia_s"
        ])

        for columna in columnas:

            valores = grupo[columna]

            if columna == "test_Cobertura":

                # Para cobertura, mejor significa
                # mayor cercania al cuantil nominal.

                distancia = (
                    valores - CONFIG["cuantil"]
                ).abs()

                mejor = valores.loc[
                    distancia.idxmin()
                ]

                peor = valores.loc[
                    distancia.idxmax()
                ]

            else:

                mejor = valores.min()

                peor = valores.max()

            filas.append({
                "arquitectura": arquitectura,
                "metrica": columna,
                "ejecuciones": len(valores),
                "media": valores.mean(),
                "desviacion_estandar": valores.std(ddof=1),
                "minimo": valores.min(),
                "maximo": valores.max(),
                "mejor": mejor,
                "peor": peor,
                "mediana": valores.median()
            })

    return pd.DataFrame(filas)


def seleccionar_modelo(arquitectura, tabla):

    # Seleccion exclusivamente por validacion.

    ordenada = tabla.sort_values(
        ["MAE", "Pinball", "semilla"]
    )

    mejor = ordenada.iloc[0].to_dict()

    origen = (
        MODELOS / f"{mejor['nombre']}.pt"
    )

    destino = (
        MODELOS
        / f"{arquitectura.lower()}_definitivo.pt"
    )

    shutil.copy2(origen, destino)

    shutil.copy2(
        NEURONALES
        / f"{mejor['nombre']}_historial.csv",
        RESULTADOS
        / f"{arquitectura.lower()}_definitivo_historial.csv"
    )

    guardar_json(
        RESULTADOS
        / f"mejor_semilla_{arquitectura.lower()}.json",
        mejor
    )

    print("\nMODELO DEFINITIVO:", arquitectura)

    print("Semilla:", mejor["semilla"])

    print("MAE validacion:", mejor["MAE"])

    print("MAE prueba:", mejor["test_MAE"])

    print("RMSE prueba:", mejor["test_RMSE"])

    print("MASE prueba:", mejor["test_MASE"])

    print("Pinball prueba:", mejor["test_Pinball"])

    print("Cobertura prueba:", mejor["test_Cobertura"])

    print("Archivo:", destino.name)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--arquitectura",
        choices=["MLP", "GRU", "ambas"],
        default="ambas"
    )

    parser.add_argument(
        "--ver-config",
        action="store_true"
    )

    args = parser.parse_args()

    arquitecturas = (
        ["MLP", "GRU"]
        if args.arquitectura == "ambas"
        else [args.arquitectura]
    )

    semillas = list(range(30))

    inicio = time.perf_counter()

    print("=" * 70)

    print("EXPERIMENTOS FINALES DE LOGISTICA")

    print("=" * 70)

    for arquitectura in arquitecturas:

        configuracion = cargar_configuracion(
            arquitectura
        )

        print("\nArquitectura:", arquitectura)

        print("Configuracion:", configuracion["id"])

        print("Semillas:", semillas)

        if args.ver_config:

            print(
                json.dumps(
                    configuracion,
                    indent=4
                )
            )

            continue

        resultados = []

        for indice, semilla in enumerate(
            semillas,
            start=1
        ):

            print(
                f"\nProgreso {arquitectura}: "
                f"{indice}/30",
                flush=True
            )

            resultado = ejecutar_semilla(
                arquitectura,
                configuracion,
                semilla
            )

            resultados.append(resultado)

            pd.DataFrame(resultados).to_csv(
                RESULTADOS
                / f"progreso_{arquitectura.lower()}.csv",
                index=False
            )

        tabla = pd.DataFrame(resultados)

        assert len(tabla) == 30

        assert tabla["semilla"].nunique() == 30

        assert set(tabla["semilla"]) == set(semillas)

        assert (tabla["ventanas_prueba"] == 899).all()

        tabla.to_csv(
            RESULTADOS
            / f"resultados_{arquitectura.lower()}.csv",
            index=False
        )

        seleccionar_modelo(
            arquitectura,
            tabla
        )

        resumen = resumir_resultados(tabla)

        resumen.to_csv(
            RESULTADOS
            / f"resumen_{arquitectura.lower()}.csv",
            index=False
        )

        print("\nRESUMEN:", arquitectura)

        print(
            resumen.to_string(index=False)
        )

    if args.ver_config:
        return

    archivos = [
        RESULTADOS / "resultados_mlp.csv",
        RESULTADOS / "resultados_gru.csv"
    ]

    if all(archivo.exists() for archivo in archivos):

        tabla = pd.concat(
            [
                pd.read_csv(archivo)
                for archivo in archivos
            ],
            ignore_index=True
        )

        assert len(tabla) == 60

        assert not tabla.duplicated(
            ["arquitectura", "semilla"]
        ).any()

        tabla.to_csv(
            RESULTADOS / "resultados_completos.csv",
            index=False
        )

        resumen = resumir_resultados(tabla)

        resumen.to_csv(
            RESULTADOS / "resumen_estadistico.csv",
            index=False
        )

        print("\n" + "=" * 70)

        print("RESUMEN ESTADISTICO COMPLETO")

        print("=" * 70)

        print(
            resumen.to_string(index=False)
        )

        print("\nEjecuciones finales:", len(tabla))

        print(
            "Tiempo acumulado de entrenamiento:",
            round(tabla["tiempo_s"].sum(), 2),
            "segundos"
        )

    print(
        "\nTiempo de esta ejecucion:",
        round(time.perf_counter() - inicio, 2),
        "segundos"
    )

    print("\nEXPERIMENTOS FINALIZADOS CORRECTAMENTE")


if __name__ == "__main__":

    main()
