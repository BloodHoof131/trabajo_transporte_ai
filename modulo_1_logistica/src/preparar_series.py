
from pathlib import Path
from collections import Counter
import time

import pandas as pd


BASE = Path(__file__).resolve().parents[1]

ORIGINALES = BASE / "datos" / "originales"
PROCESADOS = BASE / "datos" / "procesados"
RESULTADOS = BASE / "resultados" / "inspeccion"

PROCESADOS.mkdir(parents=True, exist_ok=True)
RESULTADOS.mkdir(parents=True, exist_ok=True)

TAMANO_BLOQUE = 250_000

FECHA_MINIMA = pd.Timestamp("2019-01-01")
FECHA_MAXIMA = pd.Timestamp("2026-12-07")

RUTAS = {
    "05001-05615": "Medellin - Rionegro",
    "50001-11001": "Villavicencio - Bogota",
    "66001-63001": "Pereira - Armenia",
    "05001-05440": "Medellin - Marinilla",
    "73001-11001": "Ibague - Bogota",
    "13001-08001": "Cartagena - Barranquilla"
}

COLUMNAS = [
    "MUNICIPIO_ORIGEN_RUTA",
    "MUNICIPIO_DESTINO_RUTA",
    "FECHA_DESPACHO",
    "CLASE_VEHICULO",
    "TIPO_DESPACHO",
    "PASAJEROS",
    "DESPACHOS"
]


def acumular(contador, serie):
    contador.update(serie.to_dict())


def main():
    inicio = time.perf_counter()

    archivo = next(ORIGINALES.glob("*.csv"))

    print("=" * 70)
    print("PREPARACION DE SERIES TEMPORALES")
    print("=" * 70)

    registros = 0
    fechas_fuera_rango = 0
    fechas_no_interpretables = 0
    valores_invalidos = 0

    mensual_registros = Counter()
    mensual_pasajeros = Counter()
    mensual_despachos = Counter()

    diario_registros = Counter()
    diario_pasajeros = Counter()
    diario_despachos = Counter()
    diario_ceros = Counter()

    vehiculos_despachos = Counter()
    vehiculos_pasajeros = Counter()

    ranking_entrenamiento = Counter()

    anomalias = []

    lector = pd.read_csv(
        archivo,
        usecols=COLUMNAS,
        dtype="string",
        chunksize=TAMANO_BLOQUE
    )

    for numero, bloque in enumerate(lector, start=1):

        registros += len(bloque)

        fechas = pd.to_datetime(
            bloque["FECHA_DESPACHO"],
            format="%Y %b %d %I:%M:%S %p",
            errors="coerce",
            cache=True
        )

        fuera_rango = fechas.notna() & (
            (fechas < FECHA_MINIMA)
            | (fechas > FECHA_MAXIMA)
        )

        fechas_fuera_rango += int(fuera_rango.sum())

        fechas_no_interpretables += int(
            fechas.isna().sum()
        )

        if fuera_rango.any():
            anomalias.append(
                bloque.loc[fuera_rango].copy()
            )

        pasajeros = pd.to_numeric(
            bloque["PASAJEROS"],
            errors="coerce"
        )

        despachos = pd.to_numeric(
            bloque["DESPACHOS"],
            errors="coerce"
        )

        origen = (
            bloque["MUNICIPIO_ORIGEN_RUTA"]
            .str.strip()
            .str.zfill(5)
        )

        destino = (
            bloque["MUNICIPIO_DESTINO_RUTA"]
            .str.strip()
            .str.zfill(5)
        )

        rutas_validas = (
            origen.str.fullmatch(r"\d{5}").fillna(False)
            & destino.str.fullmatch(r"\d{5}").fillna(False)
            & (origen != destino)
        )

        numeros_validos = (
            pasajeros.notna()
            & despachos.notna()
            & (pasajeros >= 0)
            & (despachos > 0)
        )

        valores_invalidos += int(
            (~numeros_validos).sum()
        )

        tipo = (
            bloque["TIPO_DESPACHO"]
            .str.strip()
            .str.upper()
        )

        valido = (
            fechas.notna()
            & ~fuera_rango
            & numeros_validos
            & rutas_validas
        )

        datos = pd.DataFrame({
            "fecha": fechas,
            "ruta": origen + "-" + destino,
            "pasajeros": pasajeros,
            "despachos": despachos,
            "tipo": tipo,
            "vehiculo": bloque["CLASE_VEHICULO"]
        })

        datos = datos.loc[valido].copy()

        datos["mes"] = (
            datos["fecha"].dt.strftime("%Y-%m")
        )

        # Cobertura mensual de todos los tipos de despacho.
        mensual = datos.groupby("mes").agg(
            registros=("pasajeros", "size"),
            pasajeros=("pasajeros", "sum"),
            despachos=("despachos", "sum")
        )

        acumular(
            mensual_registros,
            mensual["registros"]
        )

        acumular(
            mensual_pasajeros,
            mensual["pasajeros"]
        )

        acumular(
            mensual_despachos,
            mensual["despachos"]
        )

        # Caso de uso: despachos desde el origen.
        datos = datos.loc[
            datos["tipo"] == "ORIGEN"
        ].copy()

        # Ranking sin utilizar los anos posteriores a 2023.
        entrenamiento = datos.loc[
            datos["fecha"].dt.year.between(2021, 2023)
        ]

        acumular(
            ranking_entrenamiento,
            entrenamiento.groupby("ruta")["pasajeros"].sum()
        )

        seleccion = datos.loc[
            datos["ruta"].isin(RUTAS)
        ].copy()

        seleccion["cero_pasajeros"] = (
            seleccion["pasajeros"] == 0
        ).astype(int)

        diario = seleccion.groupby(
            ["ruta", "fecha"]
        ).agg(
            registros=("pasajeros", "size"),
            pasajeros=("pasajeros", "sum"),
            despachos=("despachos", "sum"),
            registros_cero=("cero_pasajeros", "sum")
        )

        acumular(
            diario_registros,
            diario["registros"]
        )

        acumular(
            diario_pasajeros,
            diario["pasajeros"]
        )

        acumular(
            diario_despachos,
            diario["despachos"]
        )

        acumular(
            diario_ceros,
            diario["registros_cero"]
        )

        # Composicion historica de la flota.
        flota = seleccion.groupby(
            ["ruta", "vehiculo"]
        ).agg(
            pasajeros=("pasajeros", "sum"),
            despachos=("despachos", "sum")
        )

        acumular(
            vehiculos_pasajeros,
            flota["pasajeros"]
        )

        acumular(
            vehiculos_despachos,
            flota["despachos"]
        )

        if numero % 10 == 0:
            print(
                f"Bloques: {numero} | "
                f"Registros: {registros:,} | "
                f"Tiempo: {time.perf_counter() - inicio:.1f} s",
                flush=True
            )

    # Resumen mensual.
    mensual = pd.DataFrame([
        {
            "mes": mes,
            "registros": mensual_registros[mes],
            "pasajeros": mensual_pasajeros[mes],
            "despachos": mensual_despachos[mes]
        }
        for mes in sorted(mensual_registros)
    ])

    mensual.to_csv(
        RESULTADOS / "resumen_mensual.csv",
        index=False
    )

    # Series diarias observadas.
    series = pd.DataFrame([
        {
            "ruta": ruta,
            "nombre_ruta": RUTAS[ruta],
            "fecha": fecha,
            "registros": cantidad,
            "pasajeros": diario_pasajeros[(ruta, fecha)],
            "despachos": diario_despachos[(ruta, fecha)],
            "registros_cero": diario_ceros[(ruta, fecha)]
        }
        for (ruta, fecha), cantidad
        in diario_registros.items()
    ])

    series = series.sort_values(
        ["ruta", "fecha"]
    ).reset_index(drop=True)

    series.to_csv(
        PROCESADOS / "series_diarias_observadas.csv.gz",
        index=False,
        compression={
            "method": "gzip",
            "mtime": 0
        }
    )

    # Ranking del periodo de entrenamiento candidato.
    ranking = pd.DataFrame(
        ranking_entrenamiento.most_common(),
        columns=["ruta", "pasajeros"]
    )

    ranking.to_csv(
        RESULTADOS / "ranking_2021_2023.csv",
        index=False
    )

    # Distribucion de clases de vehiculos.
    flota = pd.DataFrame([
        {
            "ruta": ruta,
            "nombre_ruta": RUTAS[ruta],
            "vehiculo": vehiculo,
            "despachos": cantidad,
            "pasajeros": vehiculos_pasajeros[(ruta, vehiculo)]
        }
        for (ruta, vehiculo), cantidad
        in vehiculos_despachos.items()
    ])

    flota["proporcion_despachos"] = (
        flota["despachos"]
        / flota.groupby("ruta")["despachos"].transform("sum")
    )

    flota["pasajeros_por_despacho"] = (
        flota["pasajeros"] / flota["despachos"]
    )

    flota = flota.sort_values(
        ["ruta", "despachos"],
        ascending=[True, False]
    )

    flota.to_csv(
        RESULTADOS / "composicion_flota.csv",
        index=False
    )

    # Evidencia de fechas fuera del periodo valido.
    if anomalias:
        pd.concat(
            anomalias,
            ignore_index=True
        ).to_csv(
            RESULTADOS / "fechas_anomalas.csv",
            index=False
        )

    # Cobertura anual por ruta.
    cobertura = series.copy()

    cobertura["anio"] = (
        cobertura["fecha"].dt.year
    )

    cobertura = cobertura.groupby(
        ["ruta", "nombre_ruta", "anio"]
    ).agg(
        dias_observados=("fecha", "nunique"),
        pasajeros=("pasajeros", "sum"),
        despachos=("despachos", "sum"),
        primera_fecha=("fecha", "min"),
        ultima_fecha=("fecha", "max")
    ).reset_index()

    cobertura["dias_anio"] = cobertura["anio"].map(
        lambda anio: 366
        if pd.Timestamp(
            year=int(anio), month=1, day=1
        ).is_leap_year
        else 365
    )

    cobertura["cobertura_pct"] = (
        100
        * cobertura["dias_observados"]
        / cobertura["dias_anio"]
    ).round(2)

    cobertura.to_csv(
        RESULTADOS / "cobertura_anual_rutas.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("RESULTADOS DE PREPARACION")
    print("=" * 70)

    print("Registros leidos:", registros)
    print("Fechas fuera del rango:", fechas_fuera_rango)
    print("Fechas no interpretables:", fechas_no_interpretables)
    print("Valores numericos invalidos:", valores_invalidos)
    print("Observaciones diarias:", len(series))
    print("Rutas candidatas:", series["ruta"].nunique())

    print("\nRESUMEN MENSUAL")
    print(mensual.to_string(index=False))

    print("\nTOP 20 RUTAS DEL PERIODO 2021-2023")
    print(ranking.head(20).to_string(index=False))

    print("\nCOBERTURA ANUAL POR RUTA")
    print(cobertura.to_string(index=False))

    print("\nCOMPOSICION DE LA FLOTA")
    print(flota.to_string(index=False))

    if anomalias:
        print("\nFECHAS ANOMALAS DETECTADAS")
        print(
            pd.concat(
                anomalias,
                ignore_index=True
            ).head(20).to_string(index=False)
        )

    print("\nTiempo total:",
          round(time.perf_counter() - inicio, 2),
          "segundos")

    print("PREPARACION FINALIZADA CORRECTAMENTE")


if __name__ == "__main__":
    main()
