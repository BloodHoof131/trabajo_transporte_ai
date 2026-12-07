
from pathlib import Path
import time
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm


BASE = Path(__file__).resolve().parents[1]

INSPECCION = BASE / "resultados" / "inspeccion"
PROCESADOS = BASE / "datos" / "procesados"
RESULTADOS = BASE / "resultados" / "particiones"

PROCESADOS.mkdir(parents=True, exist_ok=True)
RESULTADOS.mkdir(parents=True, exist_ok=True)

SEMILLA = 42

UMBRAL_PHASH = 6
UMBRAL_DHASH = 4

PROPORCIONES = np.array([0.70, 0.15, 0.15])

CLASES = [
    "other_activities",
    "safe_driving",
    "talking_phone",
    "texting_phone",
    "turning"
]

PARTICIONES = [
    "entrenamiento",
    "validacion",
    "prueba"
]

BITS = np.array(
    [int(i).bit_count() for i in range(256)],
    dtype=np.uint8
)


class UnionFind:

    def __init__(self, n):

        self.padre = np.arange(n)
        self.tamano = np.ones(n, dtype=np.int64)

    def encontrar(self, x):

        while self.padre[x] != x:

            self.padre[x] = self.padre[
                self.padre[x]
            ]

            x = self.padre[x]

        return int(x)

    def unir(self, a, b):

        a = self.encontrar(a)
        b = self.encontrar(b)

        if a == b:
            return

        if self.tamano[a] < self.tamano[b]:
            a, b = b, a

        self.padre[b] = a

        self.tamano[a] += self.tamano[b]


def convertir_hashes(serie):

    return np.array(
        [int(str(x), 16) for x in serie],
        dtype=np.uint64
    )


def distancias_hamming(valor, valores):

    xor = np.bitwise_xor(
        valor,
        valores
    )

    bytes_xor = xor.view(
        np.uint8
    ).reshape(-1, 8)

    return BITS[bytes_xor].sum(axis=1)


def agrupar_imagenes(tabla):

    phash = convertir_hashes(tabla["phash"])

    dhash = convertir_hashes(tabla["dhash"])

    espejo = convertir_hashes(
        tabla["phash_espejo"]
    )

    n = len(tabla)

    grupos = UnionFind(n)

    conexiones = []

    # Agrupar coincidencias exactas.

    for columna in ["sha256", "hash_pixeles"]:

        for indices in tabla.groupby(
            columna
        ).indices.values():

            if len(indices) > 1:

                for j in indices[1:]:

                    grupos.unir(
                        int(indices[0]),
                        int(j)
                    )

    # Comparar todos los pares sin construir
    # una matriz completa de distancias.

    for i in tqdm(
        range(n - 1),
        desc="Comparando hashes"
    ):

        distancia_p = distancias_hamming(
            phash[i],
            phash[i + 1:]
        )

        distancia_d = distancias_hamming(
            dhash[i],
            dhash[i + 1:]
        )

        distancia_e1 = distancias_hamming(
            espejo[i],
            phash[i + 1:]
        )

        distancia_e2 = distancias_hamming(
            phash[i],
            espejo[i + 1:]
        )

        distancia_e = np.minimum(
            distancia_e1,
            distancia_e2
        )

        # Regla revisada: coincidencia exacta o evidencia conjunta.
        similares = (
            (distancia_p == 0)
            | (distancia_e == 0)
            | ((distancia_p <= UMBRAL_PHASH) & (distancia_d <= UMBRAL_DHASH))
        )

        candidatos = np.flatnonzero(similares)

        for k in candidatos:

            j = i + 1 + int(k)

            grupos.unir(i, j)

            conexiones.append({
                "indice_a": i,
                "indice_b": j,
                "distancia_phash": int(distancia_p[k]),
                "distancia_dhash": int(distancia_d[k]),
                "distancia_espejo": int(distancia_e[k])
            })

    raices = [
        grupos.encontrar(i)
        for i in range(n)
    ]

    tabla["grupo"] = pd.factorize(
    np.asarray(raices, dtype=np.int64)
)[0]

    pares = pd.DataFrame(
        conexiones,
        columns=[
            "indice_a",
            "indice_b",
            "distancia_phash",
            "distancia_dhash",
            "distancia_espejo"
        ]
    )

    return tabla, pares


def evaluar_particion(tabla, asignacion):

    conteos = pd.crosstab(
        tabla["clase"],
        asignacion
    ).reindex(
        index=CLASES,
        columns=PARTICIONES,
        fill_value=0
    )

    valores = conteos.to_numpy()

    if (valores == 0).any():

        return float("inf")

    totales_clase = valores.sum(
        axis=1,
        keepdims=True
    )

    proporciones_clase = (
        valores / totales_clase
    )

    error_clases = np.mean(
        (proporciones_clase - PROPORCIONES) ** 2
    )

    proporciones_globales = (
        valores.sum(axis=0) / len(tabla)
    )

    error_global = np.mean(
        (proporciones_globales - PROPORCIONES) ** 2
    )

    return float(
        error_clases + error_global
    )


def buscar_particion(tabla):

    n = len(tabla)

    indices = np.arange(n)

    grupos = tabla["grupo"].to_numpy()

    mejor_error = float("inf")

    mejor_asignacion = None

    mejor_semilla = None

    for intento in tqdm(
        range(300),
        desc="Buscando particion balanceada"
    ):

        semilla = SEMILLA + intento

        divisor = GroupShuffleSplit(
            n_splits=1,
            test_size=0.30,
            random_state=semilla
        )

        entrenamiento, restante = next(
            divisor.split(
                indices,
                groups=grupos
            )
        )

        divisor_restante = GroupShuffleSplit(
            n_splits=1,
            test_size=0.50,
            random_state=semilla + 1000
        )

        val_local, test_local = next(
            divisor_restante.split(
                restante,
                groups=grupos[restante]
            )
        )

        validacion = restante[val_local]
        prueba = restante[test_local]

        asignacion = np.empty(
            n,
            dtype="<U20"
        )

        asignacion[entrenamiento] = "entrenamiento"
        asignacion[validacion] = "validacion"
        asignacion[prueba] = "prueba"

        error = evaluar_particion(
            tabla,
            asignacion
        )

        if error < mejor_error:

            mejor_error = error

            mejor_asignacion = asignacion.copy()

            mejor_semilla = semilla

    if mejor_asignacion is None:

        raise RuntimeError(
            "No se encontro una particion valida"
        )

    tabla["particion"] = mejor_asignacion

    return tabla, mejor_error, mejor_semilla


def verificar_particiones(tabla, pares):

    grupos = tabla.groupby(
        "grupo"
    )["particion"].nunique()

    assert (grupos == 1).all()

    for columna in [
        "sha256",
        "hash_pixeles",
        "phash"
    ]:

        coincidencias = tabla.groupby(
            columna
        )["particion"].nunique()

        assert (coincidencias == 1).all()

    asignaciones = tabla[
        "particion"
    ].to_numpy()

    if len(pares):

        a = pares["indice_a"].to_numpy(
            dtype=np.int64
        )

        b = pares["indice_b"].to_numpy(
            dtype=np.int64
        )

        fugas = int(
            (asignaciones[a] != asignaciones[b]).sum()
        )

    else:

        fugas = 0

    assert fugas == 0

    assert not tabla["archivo"].duplicated().any()

    for particion in PARTICIONES:

        clases = set(
            tabla.loc[
                tabla["particion"] == particion,
                "clase"
            ]
        )

        assert clases == set(CLASES)

    print("\nVERIFICACIONES")

    print("Grupos compartidos: 0")
    print("Hashes exactos compartidos: 0")
    print("Pares similares entre particiones:", fugas)
    print("Archivos duplicados: 0")
    print("Todas las clases presentes: OK")


def main():

    inicio = time.perf_counter()

    tabla = pd.read_csv(
        INSPECCION / "inventario_imagenes.csv",
        dtype={
            "phash": str,
            "dhash": str,
            "phash_espejo": str,
            "sha256": str,
            "hash_pixeles": str
        }
    ).reset_index(drop=True)

    tabla["clase_id"] = tabla["clase"].map({
        clase: i
        for i, clase in enumerate(CLASES)
    })

    assert tabla["clase_id"].notna().all()

    print("=" * 70)
    print("AGRUPACION Y PARTICION DE IMAGENES")
    print("=" * 70)

    print("Imagenes validas:", len(tabla))
    print("Umbral pHash:", UMBRAL_PHASH)
    print("Umbral dHash:", UMBRAL_DHASH)

    tabla, pares = agrupar_imagenes(tabla)

    resumen_grupos = tabla.groupby("grupo").agg(
        imagenes=("archivo", "count"),
        clases=("clase", "nunique")
    ).reset_index()

    resumen_grupos = resumen_grupos.sort_values(
        "imagenes",
        ascending=False
    )

    conflictos = resumen_grupos[
        resumen_grupos["clases"] > 1
    ]

    print("\nRESUMEN DE AGRUPACION")

    print("Grupos totales:", len(resumen_grupos))

    print(
        "Grupos con varias imagenes:",
        int((resumen_grupos["imagenes"] > 1).sum())
    )

    print(
        "Mayor grupo:",
        resumen_grupos["imagenes"].max()
    )

    print(
        "Grupos con etiquetas diferentes:",
        len(conflictos)
    )

    print("Pares similares detectados:", len(pares))

    print("\n20 GRUPOS MAS GRANDES")

    print(
        resumen_grupos.head(20).to_string(index=False)
    )

    resumen_grupos.to_csv(
        RESULTADOS / "resumen_grupos.csv",
        index=False
    )

    pares.to_csv(
        RESULTADOS / "pares_similares.csv.gz",
        index=False,
        compression={
            "method": "gzip",
            "mtime": 0
        }
    )

    tabla[
        tabla["grupo"].isin(conflictos["grupo"])
    ].to_csv(
        RESULTADOS / "grupos_etiquetas_mixtas.csv",
        index=False
    )

    tabla, error, semilla = buscar_particion(tabla)

    verificar_particiones(tabla, pares)

    conteos = pd.crosstab(
        tabla["clase"],
        tabla["particion"]
    ).reindex(
        index=CLASES,
        columns=PARTICIONES,
        fill_value=0
    )

    conteos.loc["TOTAL"] = conteos.sum()

    print("\nDISTRIBUCION POR CLASE")

    print(conteos.to_string())

    print("\nPORCENTAJES GLOBALES")

    porcentajes = (
        tabla["particion"].value_counts(
            normalize=True
        ) * 100
    )

    print(porcentajes.to_string())

    conteos.to_csv(
        RESULTADOS / "distribucion_clases.csv"
    )

    tabla.to_csv(
        PROCESADOS / "particiones.csv",
        index=False
    )

    configuracion = {
        "semilla": int(semilla),
        "umbral_phash": UMBRAL_PHASH,
        "umbral_dhash": UMBRAL_DHASH,
        "proporciones_objetivo": PROPORCIONES.tolist(),
        "clases": CLASES,
        "error_particion": error,
        "imagenes_validas": len(tabla),
        "grupos": len(resumen_grupos),
        "pares_similares": len(pares),
        "grupos_etiquetas_mixtas": len(conflictos)
    }

    with open(
        RESULTADOS / "configuracion_particion.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            configuracion,
            archivo,
            indent=4
        )

    print("\nSemilla seleccionada:", semilla)
    print("Error de balance:", error)

    print(
        "Tiempo total:",
        round(time.perf_counter() - inicio, 2),
        "segundos"
    )

    print("\nPARTICIONES GENERADAS CORRECTAMENTE")


if __name__ == "__main__":

    main()
