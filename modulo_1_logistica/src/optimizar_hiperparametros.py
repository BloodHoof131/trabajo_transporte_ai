
from pathlib import Path
import argparse
import json
import time

import pandas as pd

from datos_modelos import CONFIG
from entrenamiento_redes import entrenar


BASE = Path(__file__).resolve().parents[1]

RESULTADOS = (
    BASE / "resultados" / "neuronales"
)

MODELOS = BASE / "modelos"

RESULTADOS.mkdir(parents=True, exist_ok=True)


def generar_configuraciones(arquitectura):

    # Ventana, unidades, LR, dropout,
    # weight decay, capas recurrentes.

    combinaciones = [
        (14, 32, 0.001, 0.1, 0.0001, 1),
        (28, 32, 0.001, 0.1, 0.0001, 1),
        (56, 32, 0.001, 0.1, 0.0001, 1),
        (56, 64, 0.001, 0.1, 0.0001, 1),
        (28, 64, 0.001, 0.1, 0.0001, 1),
        (56, 32, 0.0003, 0.1, 0.0001, 1),
        (56, 64, 0.0003, 0.1, 0.0001, 1),
        (56, 32, 0.003, 0.1, 0.0001, 1),
        (56, 32, 0.001, 0.0, 0.0001, 1),
        (56, 32, 0.001, 0.2, 0.0001, 1),
        (56, 32, 0.001, 0.1, 0.0010, 1),
        (56, 64, 0.001, 0.2, 0.0010, 2)
    ]

    configuraciones = []

    for indice, valores in enumerate(
        combinaciones,
        start=1
    ):

        (
            ventana,
            unidades,
            lr,
            dropout,
            regularizacion,
            capas
        ) = valores

        parametros = CONFIG[
            "entrenamiento"
        ].copy()

        parametros.update({
            "epocas_maximas": 20,
            "paciencia": 5,
            "batch_size": 128,
            "unidades_ocultas": unidades,
            "learning_rate": lr,
            "dropout": dropout,
            "weight_decay": regularizacion,
            "capas": (
                capas if arquitectura == "GRU"
                else 1
            )
        })

        configuraciones.append({
            "id": f"C{indice:02d}",
            "arquitectura": arquitectura,
            "ventana": ventana,
            "semilla": 42,
            "parametros": parametros
        })

    return configuraciones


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
            ensure_ascii=False
        )

    temporal.replace(ruta)


def ejecutar_configuracion(configuracion):

    arquitectura = configuracion[
        "arquitectura"
    ]

    identificador = configuracion["id"]

    nombre = (
        f"busqueda_{arquitectura.lower()}"
        f"_{identificador.lower()}"
    )

    archivo_resultado = (
        RESULTADOS / f"{nombre}.json"
    )

    archivo_modelo = (
        MODELOS / f"{nombre}.pt"
    )

    archivo_historial = (
        RESULTADOS
        / f"{nombre}_historial.csv"
    )

    # Permite continuar una busqueda
    # interrumpida sin repetir entrenamientos.

    if (
        archivo_resultado.exists()
        and archivo_modelo.exists()
        and archivo_historial.exists()
    ):

        with open(
            archivo_resultado,
            encoding="utf-8"
        ) as archivo:

            guardado = json.load(archivo)

        if (
            guardado["configuracion"]
            == configuracion
        ):

            print(
                nombre,
                "| Resultado reutilizado",
                flush=True
            )

            return guardado["resultado"]

    parametros = configuracion["parametros"]

    print("\n" + "-" * 70)

    print("Configuracion:", nombre)
    print("Ventana:", configuracion["ventana"])
    print("Unidades:", parametros["unidades_ocultas"])
    print("Learning rate:", parametros["learning_rate"])
    print("Dropout:", parametros["dropout"])
    print("Regularizacion:", parametros["weight_decay"])
    print("Capas:", parametros["capas"])

    resultado = entrenar(
        arquitectura=arquitectura,
        ventana=configuracion["ventana"],
        semilla=configuracion["semilla"],
        parametros=parametros.copy(),
        nombre=nombre,
        verbose=False
    )

    resultado.update({
        "configuracion": identificador,
        "unidades": parametros["unidades_ocultas"],
        "learning_rate": parametros["learning_rate"],
        "dropout": parametros["dropout"],
        "weight_decay": parametros["weight_decay"],
        "capas": parametros["capas"],
        "batch_size": parametros["batch_size"]
    })

    guardar_json(
        archivo_resultado,
        {
            "configuracion": configuracion,
            "resultado": resultado
        }
    )

    print(
        f"MAE={resultado['MAE']:.4f} | "
        f"RMSE={resultado['RMSE']:.4f} | "
        f"MASE={resultado['MASE']:.4f} | "
        f"Pinball={resultado['Pinball']:.4f} | "
        f"Cobertura={resultado['Cobertura']:.4f} | "
        f"Tiempo={resultado['tiempo_s']:.2f}s",
        flush=True
    )

    return resultado


def guardar_resumen(
    arquitectura,
    resultados,
    configuraciones
):

    tabla = pd.DataFrame(resultados)

    tabla = tabla.sort_values(
        ["MAE", "Pinball"]
    ).reset_index(drop=True)

    tabla.to_csv(
        RESULTADOS
        / f"busqueda_{arquitectura.lower()}.csv",
        index=False
    )

    mejor = tabla.iloc[0].to_dict()

    configuracion = next(
        c for c in configuraciones
        if c["id"] == mejor["configuracion"]
    )

    guardar_json(
        RESULTADOS
        / f"mejor_{arquitectura.lower()}.json",
        {
            "configuracion": configuracion,
            "resultado": mejor
        }
    )

    return tabla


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

    inicio = time.perf_counter()

    todos = []

    print("=" * 70)
    print("BUSQUEDA DE HIPERPARAMETROS")
    print("=" * 70)

    for arquitectura in arquitecturas:

        configuraciones = (
            generar_configuraciones(
                arquitectura
            )
        )

        print("\nArquitectura:", arquitectura)
        print("Configuraciones:", len(configuraciones))

        if args.ver_config:

            print(
                json.dumps(
                    configuraciones,
                    indent=4
                )
            )

            continue

        resultados = []

        for indice, configuracion in enumerate(
            configuraciones,
            start=1
        ):

            print(
                f"\nProgreso {arquitectura}: "
                f"{indice}/{len(configuraciones)}",
                flush=True
            )

            resultado = ejecutar_configuracion(
                configuracion
            )

            resultados.append(resultado)

            pd.DataFrame(resultados).to_csv(
                RESULTADOS
                / f"progreso_{arquitectura.lower()}.csv",
                index=False
            )

        tabla = guardar_resumen(
            arquitectura,
            resultados,
            configuraciones
        )

        todos.extend(resultados)

        print("\nRESULTADOS:", arquitectura)

        columnas = [
            "configuracion",
            "ventana",
            "unidades",
            "learning_rate",
            "dropout",
            "capas",
            "MAE",
            "RMSE",
            "MASE",
            "Pinball",
            "Cobertura",
            "tiempo_s"
        ]

        print(
            tabla[columnas].to_string(
                index=False
            )
        )

        print("\nMEJOR CONFIGURACION")

        print(
            tabla.iloc[0].to_string()
        )

    if args.ver_config:
        return

    tabla = pd.DataFrame(todos)

    if args.arquitectura == "ambas":

        tabla.to_csv(
            RESULTADOS
            / "busqueda_completa.csv",
            index=False
        )

    print("\n" + "=" * 70)
    print("RESUMEN DE LA BUSQUEDA")
    print("=" * 70)

    print(
        "Configuraciones procesadas:",
        len(tabla)
    )

    print(
        "Tiempo acumulado de entrenamientos:",
        round(tabla["tiempo_s"].sum(), 2),
        "segundos"
    )

    print(
        "Tiempo de esta ejecucion:",
        round(time.perf_counter() - inicio, 2),
        "segundos"
    )

    print(
        "\nBUSQUEDA FINALIZADA CORRECTAMENTE"
    )


if __name__ == "__main__":
    main()
