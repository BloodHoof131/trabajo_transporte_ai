
import numpy as np


def mae(y, pred):
    return float(
        np.mean(np.abs(y - pred))
    )


def rmse(y, pred):
    return float(
        np.sqrt(np.mean((y - pred) ** 2))
    )


def mase(y, pred, escala):
    escala = np.asarray(escala)

    if escala.ndim == 1:
        escala = escala[:, None]

    if np.any(escala <= 0):
        raise ValueError(
            "La escala MASE debe ser positiva"
        )

    return float(
        np.mean(np.abs(y - pred) / escala)
    )


def pinball_loss(y, pred, cuantil=0.9):

    error = y - pred

    return float(
        np.mean(
            np.maximum(
                cuantil * error,
                (cuantil - 1) * error
            )
        )
    )


def cobertura(y, pred_cuantil):

    return float(
        np.mean(y <= pred_cuantil)
    )


def evaluar(
    y,
    pred,
    escala,
    pred_cuantil=None,
    cuantil=0.9
):

    resultado = {
        "MAE": mae(y, pred),
        "RMSE": rmse(y, pred),
        "MASE": mase(y, pred, escala)
    }

    if pred_cuantil is not None:

        resultado["Pinball"] = pinball_loss(
            y,
            pred_cuantil,
            cuantil
        )

        resultado["Cobertura"] = cobertura(
            y,
            pred_cuantil
        )

    return resultado
