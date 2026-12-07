
from pathlib import Path
from copy import deepcopy
import random
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from datos_modelos import (
    CONFIG,
    cargar_ventanas,
    obtener_claves_comunes,
    seleccionar_periodo,
    calcular_escalas
)

from redes_neuronales import (
    RedLogistica,
    perdida_conjunta,
    contar_parametros
)

from metricas import evaluar


BASE = Path(__file__).resolve().parents[1]

MODELOS = BASE / "modelos"

RESULTADOS = (
    BASE / "resultados" / "neuronales"
)

MODELOS.mkdir(parents=True, exist_ok=True)

RESULTADOS.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(
    CONFIG["hilos_cpu"]
)

DISPOSITIVO = torch.device("cpu")


def fijar_semilla(semilla):

    random.seed(semilla)

    np.random.seed(semilla)

    torch.manual_seed(semilla)


def calcular_normalizacion(train):

    escalas = []

    for ruta in range(len(train["rutas"])):

        mascara = train["ruta_id"] == ruta

        valores = train["X_historial"][mascara]

        escala = max(
            float(valores.mean()),
            1.0
        )

        escalas.append(escala)

    return np.asarray(
        escalas,
        dtype=np.float32
    )


def crear_dataset(datos, escalas):

    ruta_id = datos["ruta_id"]

    escala = escalas[ruta_id, None]

    historial = (
        datos["X_historial"] / escala
    )

    rutas = np.eye(
        len(datos["rutas"]),
        dtype=np.float32
    )[ruta_id]

    return TensorDataset(
        torch.from_numpy(historial).float(),
        torch.from_numpy(
            datos["X_calendario"]
        ).float(),
        torch.from_numpy(rutas).float(),
        torch.from_numpy(datos["y"]).float(),
        torch.from_numpy(escala).float()
    )


def predecir(modelo, dataset):

    modelo.eval()

    medias = []
    cuantiles = []

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    with torch.no_grad():

        for h, c, r, y, escala in loader:

            media, cuantil = modelo(h, c, r)

            medias.append(
                (media * escala).numpy()
            )

            cuantiles.append(
                (cuantil * escala).numpy()
            )

    return (
        np.concatenate(medias),
        np.concatenate(cuantiles)
    )


def evaluar_perdida(modelo, dataset):

    modelo.eval()

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    acumulado = 0.0
    cantidad = 0

    with torch.no_grad():

        for h, c, r, y, escala in loader:

            media, cuantil = modelo(h, c, r)

            perdida = perdida_conjunta(
                media,
                cuantil,
                y,
                escala,
                CONFIG["cuantil"]
            )

            acumulado += (
                float(perdida) * len(y)
            )

            cantidad += len(y)

    return acumulado / cantidad


def entrenar(
    arquitectura,
    ventana,
    semilla,
    parametros,
    nombre,
    verbose=True
):

    inicio = time.perf_counter()

    fijar_semilla(semilla)

    comunes = obtener_claves_comunes()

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

    escalas = calcular_normalizacion(train)

    escalas_mase = calcular_escalas(
        datos["rutas"]
    )

    dataset_train = crear_dataset(
        train,
        escalas
    )

    dataset_val = crear_dataset(
        val,
        escalas
    )

    generador = torch.Generator()

    generador.manual_seed(semilla)

    loader = DataLoader(
        dataset_train,
        batch_size=parametros["batch_size"],
        shuffle=True,
        generator=generador,
        num_workers=0
    )

    argumentos_modelo = {
        "arquitectura": arquitectura,
        "ventana": ventana,
        "horizonte": CONFIG["horizonte"],
        "variables_calendario": len(
            datos["variables_calendario"]
        ),
        "numero_rutas": len(datos["rutas"]),
        "unidades": parametros["unidades_ocultas"],
        "capas": parametros.get("capas", 1),
        "dropout": parametros["dropout"]
    }

    modelo = RedLogistica(
        **argumentos_modelo
    ).to(DISPOSITIVO)

    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=parametros["learning_rate"],
        weight_decay=parametros["weight_decay"]
    )

    mejor_perdida = float("inf")

    mejor_estado = None

    mejor_epoca = 0

    sin_mejora = 0

    historial = []

    if verbose:

        print("\n" + "=" * 60)

        print("Arquitectura:", arquitectura)

        print("Ventana:", ventana)

        print("Semilla:", semilla)

        print(
            "Parametros:",
            contar_parametros(modelo)
        )

    for epoca in range(
        1,
        parametros["epocas_maximas"] + 1
    ):

        modelo.train()

        acumulado = 0.0

        cantidad = 0

        tiempo_epoca = time.perf_counter()

        for h, c, r, y, escala in loader:

            optimizador.zero_grad()

            media, cuantil = modelo(
                h,
                c,
                r
            )

            perdida = perdida_conjunta(
                media,
                cuantil,
                y,
                escala,
                CONFIG["cuantil"]
            )

            if not torch.isfinite(perdida):

                raise RuntimeError(
                    "Perdida no finita"
                )

            perdida.backward()

            torch.nn.utils.clip_grad_norm_(
                modelo.parameters(),
                max_norm=5.0
            )

            optimizador.step()

            acumulado += (
                float(perdida.detach()) * len(y)
            )

            cantidad += len(y)

        perdida_train = acumulado / cantidad

        perdida_val = evaluar_perdida(
            modelo,
            dataset_val
        )

        pred, p90 = predecir(
            modelo,
            dataset_val
        )

        metricas = evaluar(
            val["y"],
            pred,
            escalas_mase[val["ruta_id"]],
            p90,
            CONFIG["cuantil"]
        )

        historial.append({
            "epoca": epoca,
            "loss_train": perdida_train,
            "loss_val": perdida_val,
            "tiempo_s": (
                time.perf_counter() - tiempo_epoca
            ),
            **metricas
        })

        if verbose:

            print(
                f"Epoca {epoca:02d} | "
                f"Loss train={perdida_train:.5f} | "
                f"Loss val={perdida_val:.5f} | "
                f"MAE={metricas['MAE']:.2f} | "
                f"Pinball={metricas['Pinball']:.2f} | "
                f"Tiempo={historial[-1]['tiempo_s']:.2f}s",
                flush=True
            )

        if perdida_val < mejor_perdida - 1e-5:

            mejor_perdida = perdida_val

            mejor_estado = deepcopy(
                modelo.state_dict()
            )

            mejor_epoca = epoca

            sin_mejora = 0

        else:

            sin_mejora += 1

        if sin_mejora >= parametros["paciencia"]:

            if verbose:

                print("Early stopping")

            break

    if mejor_estado is None:

        raise RuntimeError(
            "No se obtuvo un modelo valido"
        )

    modelo.load_state_dict(mejor_estado)

    pred, p90 = predecir(
        modelo,
        dataset_val
    )

    metricas = evaluar(
        val["y"],
        pred,
        escalas_mase[val["ruta_id"]],
        p90,
        CONFIG["cuantil"]
    )

    archivo_modelo = MODELOS / f"{nombre}.pt"

    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "argumentos_modelo": argumentos_modelo,
            "escalas": escalas.tolist(),
            "rutas": datos["rutas"].tolist(),
            "variables_calendario": (
                datos["variables_calendario"].tolist()
            ),
            "semilla": semilla,
            "parametros_entrenamiento": parametros,
            "mejor_epoca": mejor_epoca,
            "metricas_validacion": metricas
        },
        archivo_modelo
    )

    pd.DataFrame(historial).to_csv(
        RESULTADOS / f"{nombre}_historial.csv",
        index=False
    )

    resultado = {
        "nombre": nombre,
        "arquitectura": arquitectura,
        "ventana": ventana,
        "semilla": semilla,
        "parametros_entrenables": (
            contar_parametros(modelo)
        ),
        "mejor_epoca": mejor_epoca,
        "epocas_ejecutadas": len(historial),
        "tiempo_s": time.perf_counter() - inicio,
        "loss_val": mejor_perdida,
        **metricas
    }

    if verbose:

        print("\nRESULTADO FINAL")

        for clave, valor in resultado.items():

            print(clave, valor)

    return resultado
