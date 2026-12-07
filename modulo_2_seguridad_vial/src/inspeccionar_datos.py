
from pathlib import Path
from collections import Counter
import hashlib
import time

import pandas as pd
import numpy as np
import imagehash

from PIL import Image, ImageOps
from tqdm import tqdm


BASE = Path(__file__).resolve().parents[1]

ORIGINALES = BASE / "datos" / "originales"

RESULTADOS = BASE / "resultados" / "inspeccion"

RESULTADOS.mkdir(parents=True, exist_ok=True)

CLASES = [
    "other_activities",
    "safe_driving",
    "talking_phone",
    "texting_phone",
    "turning"
]

EXTENSIONES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def obtener_hash_archivo(ruta):

    sha = hashlib.sha256()

    with open(ruta, "rb") as archivo:

        for bloque in iter(
            lambda: archivo.read(65536),
            b""
        ):

            sha.update(bloque)

    return sha.hexdigest()


def identificar_clase(ruta):

    for parte in ruta.parts:

        if parte.lower() in CLASES:

            return parte.lower()

    return None


def inspeccionar_imagen(ruta):

    clase = identificar_clase(ruta)

    if clase is None:

        raise ValueError(
            "Clase no identificada"
        )

    with Image.open(ruta) as original:

        formato = original.format

        imagen = ImageOps.exif_transpose(
            original
        ).convert("RGB")

        ancho, alto = imagen.size

        reducida = imagen.resize(
            (128, 128)
        )

        pixeles = np.asarray(
            reducida,
            dtype=np.float32
        )

        gris = np.asarray(
            reducida.convert("L"),
            dtype=np.float32
        )

        brillo = float(gris.mean())

        contraste = float(gris.std())

        hash_perceptual = str(
            imagehash.phash(imagen)
        )

        hash_diferencias = str(
            imagehash.dhash(imagen)
        )

        hash_espejo = str(
            imagehash.phash(
                ImageOps.mirror(imagen)
            )
        )

        hash_pixeles = hashlib.sha256(
            f"{ancho}x{alto}:".encode()
            + imagen.tobytes()
        ).hexdigest()

        return {
            "archivo": ruta.relative_to(
                ORIGINALES
            ).as_posix(),
            "clase": clase,
            "ancho": ancho,
            "alto": alto,
            "formato": formato,
            "bytes": ruta.stat().st_size,
            "relacion_aspecto": ancho / alto,
            "brillo": brillo,
            "contraste": contraste,
            "media_rojo": float(
                pixeles[:, :, 0].mean()
            ),
            "media_verde": float(
                pixeles[:, :, 1].mean()
            ),
            "media_azul": float(
                pixeles[:, :, 2].mean()
            ),
            "sha256": obtener_hash_archivo(ruta),
            "hash_pixeles": hash_pixeles,
            "phash": hash_perceptual,
            "dhash": hash_diferencias,
            "phash_espejo": hash_espejo
        }


def main():

    inicio = time.perf_counter()

    archivos = sorted(
        ruta
        for ruta in ORIGINALES.rglob("*")
        if ruta.is_file()
        and ruta.suffix.lower() in EXTENSIONES
    )

    if not archivos:

        raise FileNotFoundError(
            "No se encontraron imagenes"
        )

    print("=" * 70)
    print("INSPECCION DEL DATASET DE SEGURIDAD VIAL")
    print("=" * 70)

    print("Imagenes encontradas:", len(archivos))

    registros = []

    errores = []

    for ruta in tqdm(
        archivos,
        desc="Inspeccionando imagenes"
    ):

        try:

            registros.append(
                inspeccionar_imagen(ruta)
            )

        except Exception as error:

            errores.append({
                "archivo": ruta.relative_to(
                    ORIGINALES
                ).as_posix(),
                "error": str(error)
            })

    tabla = pd.DataFrame(registros)

    if tabla.empty:

        raise RuntimeError(
            "No se encontraron imagenes validas"
        )

    tabla.to_csv(
        RESULTADOS / "inventario_imagenes.csv",
        index=False
    )

    pd.DataFrame(
        errores,
        columns=["archivo", "error"]
    ).to_csv(
        RESULTADOS / "imagenes_invalidas.csv",
        index=False
    )

    resumen = tabla.groupby("clase").agg(
        imagenes=("archivo", "count"),
        ancho_min=("ancho", "min"),
        ancho_mediano=("ancho", "median"),
        ancho_max=("ancho", "max"),
        alto_min=("alto", "min"),
        alto_mediano=("alto", "median"),
        alto_max=("alto", "max"),
        brillo_medio=("brillo", "mean"),
        contraste_medio=("contraste", "mean"),
        bytes_totales=("bytes", "sum")
    ).reset_index()

    resumen["porcentaje"] = (
        100 * resumen["imagenes"]
        / len(tabla)
    )

    resumen.to_csv(
        RESULTADOS / "resumen_clases.csv",
        index=False
    )

    resoluciones = (
        tabla.groupby(["ancho", "alto"])
        .size()
        .reset_index(name="imagenes")
        .sort_values(
            "imagenes",
            ascending=False
        )
    )

    resoluciones.to_csv(
        RESULTADOS / "resoluciones.csv",
        index=False
    )

    duplicados_archivo = tabla[
        tabla.duplicated(
            "sha256",
            keep=False
        )
    ].sort_values("sha256")

    duplicados_pixeles = tabla[
        tabla.duplicated(
            "hash_pixeles",
            keep=False
        )
    ].sort_values("hash_pixeles")

    duplicados_perceptuales = tabla[
        tabla.duplicated(
            "phash",
            keep=False
        )
    ].sort_values("phash")

    duplicados_archivo.to_csv(
        RESULTADOS / "duplicados_archivo.csv",
        index=False
    )

    duplicados_pixeles.to_csv(
        RESULTADOS / "duplicados_pixeles.csv",
        index=False
    )

    duplicados_perceptuales.to_csv(
        RESULTADOS / "duplicados_phash.csv",
        index=False
    )

    print("\nRESUMEN POR CLASE")

    print(
        resumen.to_string(index=False)
    )

    print("\nRESOLUCIONES MAS FRECUENTES")

    print(
        resoluciones.head(15).to_string(
            index=False
        )
    )

    print("\nFORMATOS")

    print(
        tabla["formato"].value_counts()
    )

    print("\nDUPLICADOS")

    print(
        "Archivos con SHA256 repetido:",
        len(duplicados_archivo)
    )

    print(
        "Imagenes con pixeles identicos:",
        len(duplicados_pixeles)
    )

    print(
        "Imagenes con pHash identico:",
        len(duplicados_perceptuales)
    )

    print(
        "Grupos SHA256 repetidos:",
        duplicados_archivo["sha256"].nunique()
    )

    print(
        "Grupos de pixeles repetidos:",
        duplicados_pixeles[
            "hash_pixeles"
        ].nunique()
    )

    print(
        "Grupos pHash repetidos:",
        duplicados_perceptuales[
            "phash"
        ].nunique()
    )

    print("\nPOSIBLES CONFLICTOS DE ETIQUETAS")

    for columna in [
        "sha256",
        "hash_pixeles",
        "phash"
    ]:

        conflictos = (
            tabla.groupby(columna)["clase"]
            .nunique()
        )

        print(
            columna,
            "| Grupos con clases distintas:",
            int((conflictos > 1).sum())
        )

    print("\nVERIFICACIONES")

    print("Imagenes encontradas:", len(archivos))
    print("Imagenes validas:", len(tabla))
    print("Imagenes invalidas:", len(errores))
    print("Clases:", tabla["clase"].nunique())
    print("Valores faltantes:", tabla.isna().sum().sum())

    print(
        "Tamano total MiB:",
        round(
            tabla["bytes"].sum() / 1024**2,
            2
        )
    )

    assert len(tabla) + len(errores) == len(archivos)

    assert set(tabla["clase"]) == set(CLASES)

    assert not tabla["archivo"].duplicated().any()

    print(
        "\nTiempo total:",
        round(time.perf_counter() - inicio, 2),
        "segundos"
    )

    print("\nINSPECCION FINALIZADA CORRECTAMENTE")


if __name__ == "__main__":

    main()
