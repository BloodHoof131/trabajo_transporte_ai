
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
PROCESADOS = BASE / "datos" / "procesados"

with open(
    BASE / "configuracion.json",
    encoding="utf-8"
) as archivo:
    CONFIG = json.load(archivo)


def cargar_ventanas(ventana):

    archivo = (
        PROCESADOS
        / f"ventanas_{ventana}.npz"
    )

    with np.load(
        archivo,
        allow_pickle=False
    ) as datos:

        return {
            clave: datos[clave]
            for clave in datos.files
        }


def claves_muestras(datos):

    return [
        (
            str(datos["rutas"][ruta]),
            str(fecha),
            str(periodo)
        )
        for ruta, fecha, periodo in zip(
            datos["ruta_id"],
            datos["fecha_origen"],
            datos["periodo"]
        )
    ]


def obtener_claves_comunes():

    conjuntos = []

    for ventana in CONFIG["ventanas"]:

        datos = cargar_ventanas(ventana)

        conjuntos.append(
            set(claves_muestras(datos))
        )

    return set.intersection(*conjuntos)


def seleccionar_periodo(
    datos,
    periodo,
    comunes=None
):

    mascara = datos["periodo"] == periodo

    if comunes is not None:

        claves = claves_muestras(datos)

        mascara_comun = np.asarray([
            clave in comunes
            for clave in claves
        ])

        mascara = mascara & mascara_comun

    return {
        "X_historial": datos["X_historial"][mascara],
        "X_calendario": datos["X_calendario"][mascara],
        "y": datos["y"][mascara],
        "ruta_id": datos["ruta_id"][mascara],
        "fecha_origen": datos["fecha_origen"][mascara],
        "rutas": datos["rutas"],
        "variables_calendario": datos["variables_calendario"]
    }


def calcular_escalas(rutas):

    datos = pd.read_csv(
        PROCESADOS
        / "series_diarias_observadas.csv.gz",
        parse_dates=["fecha"],
        dtype={"ruta": str}
    )

    periodo = CONFIG["periodos"]["entrenamiento"]

    fechas = pd.date_range(
        periodo["inicio"],
        periodo["fin"],
        freq="D"
    )

    escalas = []

    for ruta in rutas:

        serie = (
            datos.loc[datos["ruta"] == ruta]
            .set_index("fecha")["pasajeros"]
            .reindex(fechas)
        )

        escala = float(
            serie.diff(7).abs().mean()
        )

        if not np.isfinite(escala) or escala <= 0:

            raise ValueError(
                f"Escala MASE invalida: {ruta}"
            )

        escalas.append(escala)

    return np.asarray(
        escalas,
        dtype=np.float32
    )


def matriz_tabular(datos):

    historial = datos["X_historial"]

    calendario = datos["X_calendario"]

    calendario = calendario.reshape(
        len(historial),
        -1
    )

    rutas = np.eye(
        len(datos["rutas"]),
        dtype=np.float32
    )[datos["ruta_id"]]

    return np.concatenate(
        [historial, calendario, rutas],
        axis=1
    )


if __name__ == "__main__":

    comunes = obtener_claves_comunes()

    print("CLAVES COMUNES:", len(comunes))

    for ventana in CONFIG["ventanas"]:

        datos = cargar_ventanas(ventana)

        print("\nVENTANA:", ventana)

        for periodo in CONFIG["periodos"]:

            seleccion = seleccionar_periodo(
                datos,
                periodo,
                comunes
            )

            print(
                periodo,
                len(seleccion["y"])
            )

    datos = cargar_ventanas(28)

    escalas = calcular_escalas(
        datos["rutas"]
    )

    print("\nESCALAS MASE")

    for ruta, escala in zip(
        datos["rutas"],
        escalas
    ):
        print(ruta, round(float(escala), 4))

    print("\nCARGA DE DATOS: OK")
