
from pathlib import Path
import json
import time

import holidays
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
PROCESADOS = BASE / "datos" / "procesados"
RESULTADOS = BASE / "resultados" / "inspeccion"

PROCESADOS.mkdir(parents=True, exist_ok=True)
RESULTADOS.mkdir(parents=True, exist_ok=True)

with open(
    BASE / "configuracion.json",
    encoding="utf-8"
) as archivo:
    CONFIG = json.load(archivo)


HORIZONTE = CONFIG["horizonte"]
VENTANAS = CONFIG["ventanas"]
PERIODOS = CONFIG["periodos"]


def generar_calendario():

    fechas = pd.date_range(
        "2021-01-01",
        "2026-12-31",
        freq="D"
    )

    festivos = holidays.Colombia(
        years=range(2021, 2027)
    )

    calendario = pd.DataFrame({
        "fecha": fechas
    })

    calendario["dia_semana"] = (
        calendario["fecha"].dt.day_of_week
    )

    calendario["mes"] = (
        calendario["fecha"].dt.month
    )

    calendario["dia_anio"] = (
        calendario["fecha"].dt.day_of_year
    )

    calendario["fin_semana"] = (
        calendario["dia_semana"] >= 5
    ).astype(int)

    calendario["festivo"] = (
        calendario["fecha"].map(
            lambda f: int(f.date() in festivos)
        )
    )

    calendario["nombre_festivo"] = (
        calendario["fecha"].map(
            lambda f: festivos.get(f.date(), "")
        )
    )

    calendario["lunes_festivo"] = (
        (calendario["dia_semana"] == 0)
        & (calendario["festivo"] == 1)
    ).astype(int)

    calendario["semana_sin"] = np.sin(
        2 * np.pi
        * calendario["dia_semana"] / 7
    )

    calendario["semana_cos"] = np.cos(
        2 * np.pi
        * calendario["dia_semana"] / 7
    )

    calendario["anio_sin"] = np.sin(
        2 * np.pi
        * (calendario["dia_anio"] - 1)
        / 365.2425
    )

    calendario["anio_cos"] = np.cos(
        2 * np.pi
        * (calendario["dia_anio"] - 1)
        / 365.2425
    )

    calendario["temporada_fin_anio"] = (
        (calendario["mes"] == 12)
        | (
            (calendario["mes"] == 1)
            & (calendario["fecha"].dt.day <= 15)
        )
    ).astype(int)

    calendario["tendencia"] = (
        calendario["fecha"]
        - pd.Timestamp("2021-01-01")
    ).dt.days / 365.2425

    calendario.to_csv(
        PROCESADOS / "calendario_colombia.csv",
        index=False
    )

    return calendario


def identificar_periodo(fecha_inicio, fecha_fin):

    for nombre, periodo in PERIODOS.items():

        inicio = pd.Timestamp(periodo["inicio"])
        fin = pd.Timestamp(periodo["fin"])

        if (
            fecha_inicio >= inicio
            and fecha_fin <= fin
        ):
            return nombre

    return None


def construir_ventanas(
    datos,
    calendario,
    ventana,
    rutas
):

    columnas_calendario = [
        "semana_sin",
        "semana_cos",
        "anio_sin",
        "anio_cos",
        "fin_semana",
        "festivo",
        "lunes_festivo",
        "temporada_fin_anio",
        "tendencia"
    ]

    calendario = calendario.set_index("fecha")

    historicos = []
    calendario_futuro = []
    objetivos = []
    identificadores = []
    fechas_origen = []
    periodos = []

    for indice_ruta, ruta in enumerate(rutas):

        serie = datos.loc[
            datos["ruta"] == ruta
        ].copy()

        serie = (
            serie.set_index("fecha")
            .sort_index()
        )

        fechas = pd.date_range(
            "2021-01-01",
            "2026-03-31",
            freq="D"
        )

        pasajeros = (
            serie["pasajeros"]
            .reindex(fechas)
        )

        # Los dias ausentes permanecen como NaN.
        valores = pasajeros.to_numpy(
            dtype=np.float32
        )

        exogenas = calendario.loc[
            fechas,
            columnas_calendario
        ].to_numpy(dtype=np.float32)

        for posicion in range(
            ventana,
            len(fechas) - HORIZONTE + 1
        ):

            inicio = fechas[posicion]
            fin = fechas[
                posicion + HORIZONTE - 1
            ]

            periodo = identificar_periodo(
                inicio,
                fin
            )

            if periodo is None:
                continue

            historial = valores[
                posicion - ventana:posicion
            ]

            futuro = valores[
                posicion:posicion + HORIZONTE
            ]

            # No se atraviesan huecos temporales.
            if not np.isfinite(historial).all():
                continue

            if not np.isfinite(futuro).all():
                continue

            # No usar los periodos excluidos
            # como historia del modelo.
            fecha_historial = fechas[
                posicion - ventana
            ]

            if fecha_historial.year == 2024:
                continue

            historicos.append(historial.copy())

            calendario_futuro.append(
                exogenas[
                    posicion:posicion + HORIZONTE
                ].copy()
            )

            objetivos.append(futuro.copy())

            identificadores.append(indice_ruta)

            fechas_origen.append(
                fechas[posicion - 1]
                .strftime("%Y-%m-%d")
            )

            periodos.append(periodo)

    if not objetivos:
        raise RuntimeError(
            f"No hay ventanas validas para {ventana} dias"
        )

    salida = {
        "X_historial": np.asarray(
            historicos,
            dtype=np.float32
        ),
        "X_calendario": np.asarray(
            calendario_futuro,
            dtype=np.float32
        ),
        "y": np.asarray(
            objetivos,
            dtype=np.float32
        ),
        "ruta_id": np.asarray(
            identificadores,
            dtype=np.int64
        ),
        "fecha_origen": np.asarray(
            fechas_origen,
            dtype=str
        ),
        "periodo": np.asarray(
            periodos,
            dtype=str
        ),
        "rutas": np.asarray(
            rutas,
            dtype=str
        ),
        "variables_calendario": np.asarray(
            columnas_calendario,
            dtype=str
        )
    }

    return salida


def verificar_ventanas(datos, ventana):

    X = datos["X_historial"]
    C = datos["X_calendario"]
    y = datos["y"]

    n = len(y)

    assert X.shape == (n, ventana)

    assert C.shape == (
        n,
        HORIZONTE,
        len(datos["variables_calendario"])
    )

    assert y.shape == (n, HORIZONTE)

    assert np.isfinite(X).all()
    assert np.isfinite(C).all()
    assert np.isfinite(y).all()

    assert (X >= 0).all()
    assert (y >= 0).all()

    for fecha, periodo in zip(
        datos["fecha_origen"],
        datos["periodo"]
    ):

        origen = pd.Timestamp(fecha)

        inicio = origen + pd.Timedelta(days=1)

        fin = origen + pd.Timedelta(
            days=HORIZONTE
        )

        assert identificar_periodo(
            inicio,
            fin
        ) == periodo

    print("Verificaciones de ventanas: OK")


def main():

    inicio = time.perf_counter()

    datos = pd.read_csv(
        PROCESADOS
        / "series_diarias_observadas.csv.gz",
        dtype={"ruta": str},
        parse_dates=["fecha"]
    )

    assert not datos.duplicated(
        ["ruta", "fecha"]
    ).any()

    rutas = sorted(
        datos["ruta"].unique().tolist()
    )

    calendario = generar_calendario()

    print("=" * 70)
    print("GENERACION DE VENTANAS TEMPORALES")
    print("=" * 70)

    print("Rutas:", len(rutas))
    print("Horizonte:", HORIZONTE)
    print("Ventanas:", VENTANAS)

    resumenes = []

    for ventana in VENTANAS:

        salida = construir_ventanas(
            datos,
            calendario,
            ventana,
            rutas
        )

        verificar_ventanas(
            salida,
            ventana
        )

        archivo = (
            PROCESADOS
            / f"ventanas_{ventana}.npz"
        )

        np.savez_compressed(
            archivo,
            **salida
        )

        print("\n" + "-" * 60)
        print("VENTANA:", ventana)
        print("Historial:", salida["X_historial"].shape)
        print("Calendario:", salida["X_calendario"].shape)
        print("Objetivos:", salida["y"].shape)

        resumen = pd.DataFrame({
            "ruta": salida["rutas"][
                salida["ruta_id"]
            ],
            "periodo": salida["periodo"]
        })

        tabla = pd.crosstab(
            resumen["ruta"],
            resumen["periodo"]
        )

        print(tabla.to_string())

        for periodo in PERIODOS:

            cantidad = int(
                (salida["periodo"] == periodo).sum()
            )

            print(periodo, cantidad)

            resumenes.append({
                "ventana": ventana,
                "periodo": periodo,
                "muestras": cantidad
            })

        print("Archivo:", archivo.name)
        print("Bytes:", archivo.stat().st_size)

    pd.DataFrame(resumenes).to_csv(
        RESULTADOS / "resumen_ventanas.csv",
        index=False
    )

    print("\nTiempo total:",
          round(time.perf_counter() - inicio, 2),
          "segundos")

    print("VENTANAS GENERADAS CORRECTAMENTE")


if __name__ == "__main__":
    main()
