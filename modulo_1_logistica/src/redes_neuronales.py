
import torch
from torch import nn
from torch.nn import functional as F


class RedLogistica(nn.Module):

    def __init__(
        self,
        arquitectura,
        ventana,
        horizonte=30,
        variables_calendario=9,
        numero_rutas=6,
        unidades=32,
        capas=1,
        dropout=0.1
    ):

        super().__init__()

        self.arquitectura = arquitectura.upper()
        self.ventana = ventana
        self.horizonte = horizonte

        if self.arquitectura == "GRU":

            self.gru = nn.GRU(
                input_size=1,
                hidden_size=unidades,
                num_layers=capas,
                batch_first=True,
                dropout=dropout if capas > 1 else 0
            )

            dimension_historial = unidades

        elif self.arquitectura == "MLP":

            dimension_historial = ventana

        else:

            raise ValueError(
                f"Arquitectura desconocida: {arquitectura}"
            )

        dimension_entrada = (
            dimension_historial
            + horizonte * variables_calendario
            + numero_rutas
        )

        self.red = nn.Sequential(
            nn.Linear(
                dimension_entrada,
                unidades * 2
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(
                unidades * 2,
                unidades
            ),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.salida_media = nn.Linear(
            unidades,
            horizonte
        )

        self.salida_cuantil = nn.Linear(
            unidades,
            horizonte
        )

    def forward(
        self,
        historial,
        calendario,
        rutas
    ):

        if self.arquitectura == "GRU":

            secuencia = historial.unsqueeze(-1)

            _, estado = self.gru(secuencia)

            historial = estado[-1]

        calendario = calendario.flatten(
            start_dim=1
        )

        entrada = torch.cat(
            [historial, calendario, rutas],
            dim=1
        )

        representacion = self.red(entrada)

        media = F.softplus(
            self.salida_media(representacion)
        ) + 1e-6

        cuantil = F.softplus(
            self.salida_cuantil(representacion)
        ) + 1e-6

        return media, cuantil


def perdida_conjunta(
    media,
    cuantil,
    objetivo,
    escala,
    nivel_cuantil=0.9,
    peso_cuantil=1.0
):

    # Las salidas de la red se expresan
    # en unidades normalizadas.
    media_real = media * escala

    cuantil_real = cuantil * escala

    # Perdida de Poisson sobre conteos reales.
    poisson = F.poisson_nll_loss(
        media_real,
        objetivo,
        log_input=False,
        full=False,
        reduction="none"
    )

    # Perdida cuantílica.
    error = objetivo - cuantil_real

    pinball = torch.maximum(
        nivel_cuantil * error,
        (nivel_cuantil - 1) * error
    )

    perdida = (
        poisson + peso_cuantil * pinball
    ) / escala

    return perdida.mean()


def contar_parametros(modelo):

    return sum(
        parametro.numel()
        for parametro in modelo.parameters()
        if parametro.requires_grad
    )


if __name__ == "__main__":

    torch.manual_seed(42)

    historial = torch.rand(8, 28)

    calendario = torch.rand(8, 30, 9)

    rutas = torch.eye(6)[
        torch.arange(8) % 6
    ]

    objetivo = torch.rand(8, 30) * 2000

    escala = torch.full(
        (8, 1),
        2000.0
    )

    for arquitectura in ["MLP", "GRU"]:

        modelo = RedLogistica(
            arquitectura=arquitectura,
            ventana=28
        )

        media, cuantil = modelo(
            historial,
            calendario,
            rutas
        )

        assert media.shape == (8, 30)
        assert cuantil.shape == (8, 30)

        assert (media > 0).all()
        assert (cuantil > 0).all()

        perdida = perdida_conjunta(
            media,
            cuantil,
            objetivo,
            escala
        )

        assert torch.isfinite(perdida)

        perdida.backward()

        for parametro in modelo.parameters():

            if parametro.grad is not None:

                assert torch.isfinite(
                    parametro.grad
                ).all()

        print("\nArquitectura:", arquitectura)
        print(modelo)
        print("Parametros:", contar_parametros(modelo))
        print("Media:", tuple(media.shape))
        print("Cuantil:", tuple(cuantil.shape))
        print("Perdida:", float(perdida.detach()))
        print("Gradientes: OK")

    print("\nPRUEBAS DE REDES: OK")
