
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

RESULTADOS = {
    "logistica": [
        "modulo_1_logistica/resultados/evaluacion/metricas.csv",
        "modulo_1_logistica/resultados/experimentos/resumen_estadistico.csv",
    ],
    "seguridad": [
        "modulo_2_seguridad_vial/resultados/entrenamiento/resumen.csv",
        "modulo_2_seguridad_vial/resultados/evaluacion/umbrales.csv",
    ],
    "recomendacion": [
        "modulo_3_recomendacion/resultados/comparacion.csv",
        "modulo_3_recomendacion/resultados/resumen_estadistico.csv",
    ],
}


def demo():
    inicio = time.perf_counter()

    print("=" * 65)
    print("TRANSPORTE360 AI - DEMOSTRACION DE RESULTADOS")
    print("=" * 65)

    for modulo, archivos in RESULTADOS.items():
        print(f"\n===== {modulo.upper()} =====")

        for archivo in archivos:
            ruta = ROOT / archivo

            if not ruta.is_file():
                raise FileNotFoundError(ruta)

            datos = pd.read_csv(ruta)

            if datos.empty:
                raise ValueError(f"Archivo vacio: {ruta}")

            print(f"\n{ruta.name}: {len(datos)} registros")
            print(datos.head(12).to_string(index=False))

    print("\n===== DEMOSTRACION COMPLETADA =====")
    print(f"Tiempo: {time.perf_counter() - inicio:.2f} segundos")
    print("No se realizaron nuevos entrenamientos.")


def main():
    parser = argparse.ArgumentParser(
        description="Transporte360 AI"
    )

    parser.add_argument(
        "--modo",
        choices=["demo", "app"],
        default="demo",
    )

    args = parser.parse_args()

    if args.modo == "demo":
        demo()
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(ROOT / "transporte360_app.py"),
                "--runner.magicEnabled=false",
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
