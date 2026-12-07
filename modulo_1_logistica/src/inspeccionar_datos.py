
from pathlib import Path
from collections import Counter
import time

import pandas as pd


BASE = Path(__file__).resolve().parents[1]
ORIGINALES = BASE / "datos" / "originales"
RESULTADOS = BASE / "resultados" / "inspeccion"

RESULTADOS.mkdir(parents=True, exist_ok=True)

TAMANO_BLOQUE = 250_000


def main():
    inicio = time.perf_counter()

    archivos = list(ORIGINALES.glob("*.csv"))

    if len(archivos) != 1:
        raise RuntimeError(
            f"Se esperaba un CSV y se encontraron {len(archivos)}"
        )

    archivo = archivos[0]

    print("=" * 70)
    print("INSPECCION DEL DATASET DE LOGISTICA")
    print("=" * 70)
    print("Archivo:", archivo.name)
    print("Tamano GB:", round(archivo.stat().st_size / 1e9, 3))

    columnas = pd.read_csv(archivo, nrows=0).columns.tolist()

    print("Variables:", len(columnas))
    print(columnas)

    registros = 0
    pasajeros_cero = 0
    pasajeros_negativos = 0
    despachos_cero = 0
    despachos_negativos = 0
    fechas_invalidas = 0
    rutas_invalidas = 0

    fecha_minima = None
    fecha_maxima = None

    faltantes = Counter()
    clases = Counter()
    tipos = Counter()
    servicios = Counter()
    registros_anuales = Counter()
    pasajeros_anuales = Counter()
    rutas = Counter()
    pasajeros_rutas = Counter()
    despachos_rutas = Counter()

    lector = pd.read_csv(
        archivo,
        chunksize=TAMANO_BLOQUE,
        dtype="string"
    )

    for numero, bloque in enumerate(lector, start=1):

        registros += len(bloque)

        faltantes.update(
            bloque.isna().sum().to_dict()
        )

        fechas = pd.to_datetime(
            bloque["FECHA_DESPACHO"],
            format="%Y %b %d %I:%M:%S %p",
            errors="coerce",
            cache=True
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
        )

        fechas_invalidas += int(fechas.isna().sum())
        rutas_invalidas += int((~rutas_validas).sum())

        pasajeros_cero += int((pasajeros == 0).sum())
        pasajeros_negativos += int((pasajeros < 0).sum())

        despachos_cero += int((despachos == 0).sum())
        despachos_negativos += int((despachos < 0).sum())

        if fechas.notna().any():
            minimo = fechas.min()
            maximo = fechas.max()

            if fecha_minima is None or minimo < fecha_minima:
                fecha_minima = minimo

            if fecha_maxima is None or maximo > fecha_maxima:
                fecha_maxima = maximo

        clases.update(
            bloque["CLASE_VEHICULO"]
            .fillna("SIN_DATO")
            .value_counts()
            .to_dict()
        )

        tipos.update(
            bloque["TIPO_DESPACHO"]
            .fillna("SIN_DATO")
            .value_counts()
            .to_dict()
        )

        servicios.update(
            bloque["NIVEL_SERVICIO"]
            .fillna("SIN_DATO")
            .value_counts()
            .to_dict()
        )

        temporal = pd.DataFrame({
            "anio": fechas.dt.year,
            "origen": origen,
            "destino": destino,
            "pasajeros": pasajeros,
            "despachos": despachos,
            "tipo": bloque["TIPO_DESPACHO"]
        })

        registros_anuales.update(
            temporal["anio"].value_counts().to_dict()
        )

        pasajeros_anuales.update(
            temporal.groupby("anio")["pasajeros"]
            .sum()
            .to_dict()
        )

        validos = temporal.loc[
            rutas_validas
            & fechas.notna()
            & pasajeros.notna()
            & despachos.notna()
            & (pasajeros >= 0)
            & (despachos > 0)
            & (origen != destino)
        ].copy()

        validos = validos[
            validos["tipo"].str.strip().str.upper() == "ORIGEN"
        ]

        agrupado = validos.groupby(
            ["origen", "destino"]
        ).agg(
            registros=("pasajeros", "size"),
            pasajeros=("pasajeros", "sum"),
            despachos=("despachos", "sum")
        )

        rutas.update(agrupado["registros"].to_dict())

        pasajeros_rutas.update(
            agrupado["pasajeros"].to_dict()
        )

        despachos_rutas.update(
            agrupado["despachos"].to_dict()
        )

        if numero % 5 == 0:
            print(
                f"Bloques: {numero} | "
                f"Registros: {registros:,} | "
                f"Tiempo: {time.perf_counter() - inicio:.1f} s",
                flush=True
            )

    resumen_rutas = pd.DataFrame([
        {
            "origen": origen,
            "destino": destino,
            "registros": cantidad,
            "pasajeros": pasajeros_rutas[(origen, destino)],
            "despachos": despachos_rutas[(origen, destino)]
        }
        for (origen, destino), cantidad in rutas.items()
    ], columns=[
        "origen", "destino", "registros",
        "pasajeros", "despachos"
    ])

    resumen_rutas = resumen_rutas.sort_values(
        "pasajeros",
        ascending=False
    )

    resumen_rutas.to_csv(
        RESULTADOS / "resumen_rutas.csv",
        index=False
    )

    resumen_anual = pd.DataFrame([
        {
            "anio": int(anio),
            "registros": cantidad,
            "pasajeros": pasajeros_anuales[anio]
        }
        for anio, cantidad in sorted(
            registros_anuales.items()
        )
    ])

    resumen_anual.to_csv(
        RESULTADOS / "resumen_anual.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("RESULTADOS GENERALES")
    print("=" * 70)

    print("Registros totales:", registros)
    print("Variables:", len(columnas))
    print("Fecha minima:", fecha_minima)
    print("Fecha maxima:", fecha_maxima)
    print("Fechas invalidas:", fechas_invalidas)
    print("Codigos de ruta invalidos:", rutas_invalidas)
    print("Pasajeros cero:", pasajeros_cero)
    print("Pasajeros negativos:", pasajeros_negativos)
    print("Despachos cero:", despachos_cero)
    print("Despachos negativos:", despachos_negativos)
    print("Rutas ORIGEN validas:", len(resumen_rutas))

    print("\nVALORES FALTANTES")
    for columna, cantidad in faltantes.items():
        porcentaje = 100 * cantidad / max(registros, 1)
        print(f"{columna}: {cantidad} ({porcentaje:.4f}%)")

    print("\nCLASES DE VEHICULO")
    for clase, cantidad in clases.most_common():
        print(clase, cantidad)

    print("\nTIPOS DE DESPACHO")
    for tipo, cantidad in tipos.most_common():
        print(tipo, cantidad)

    print("\nNIVELES DE SERVICIO")
    for servicio, cantidad in servicios.most_common():
        print(servicio, cantidad)

    print("\nRESUMEN ANUAL")
    print(resumen_anual.to_string(index=False))

    print("\n30 RUTAS CON MAS PASAJEROS")
    print(
        resumen_rutas.head(30).to_string(index=False)
    )

    print("\nArchivos generados:")
    print(RESULTADOS / "resumen_rutas.csv")
    print(RESULTADOS / "resumen_anual.csv")

    print(
        "\nTiempo total:",
        round(time.perf_counter() - inicio, 2),
        "segundos"
    )

    print("INSPECCION FINALIZADA CORRECTAMENTE")


if __name__ == "__main__":
    main()
