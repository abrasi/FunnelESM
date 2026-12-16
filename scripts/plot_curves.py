"""Dibuja el piloto por arquitectura, leyendo fold_0/epoch_history.json."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Guarda figuras sin necesitar una pantalla en el servidor.
import matplotlib.pyplot as plt
import pandas as pd


METRICAS = [
    ("loss", "Pérdida de entrenamiento"),
    ("eval_loss", "Pérdida de validación"),
    ("eval_macro_f1", "Macro-F1 de validación"),
    ("eval_micro_f1", "Micro-F1 de validación"),
    ("eval_jaccard", "Jaccard de validación"),
    ("eval_accuracy", "Accuracy de validación"),
]


def leer_historiales(pilot_dir):
    filas = []
    archivos = sorted(pilot_dir.glob("*_lr_*/fold_0/epoch_history.json"))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos *_lr_*/fold_0/epoch_history.json en {pilot_dir}"
        )

    for archivo in archivos:
        run = archivo.parent.parent.name
        arquitectura, lr_texto = run.rsplit("_lr_", 1)
        # Por ejemplo: 1p000em03 -> 1.000e-03. Es la LR inicial del run,
        # no la LR registrada por el scheduler al final de cada época.
        lr = float(lr_texto.replace("p", ".").replace("m", "-"))
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError(f"LR inválida en el nombre de la carpeta: {run}")
        with archivo.open(encoding="utf-8") as fichero:
            historial = json.load(fichero)
        if not isinstance(historial, list):
            raise ValueError(f"Se esperaba una lista de registros en {archivo}")

        for registro in historial:
            if "epoch" not in registro:
                continue
            metricas = {nombre: registro[nombre]
                        for nombre, _ in METRICAS if nombre in registro}
            if metricas:
                filas.append({"arquitectura": arquitectura, "lr": lr,
                              "epoch": registro["epoch"], **metricas})

    if not filas:
        raise ValueError("Los historiales no contienen métricas por época.")
    return pd.DataFrame(filas)


def dibujar(df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    learning_rates = sorted(df["lr"].unique())
    paleta = plt.get_cmap("tab10")
    colores = {lr: paleta(i % 10) for i, lr in enumerate(learning_rates)}

    for arquitectura, datos_arquitectura in df.groupby("arquitectura", sort=False):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        axes[0, 1].sharey(axes[0, 0])  # Misma escala para comparar ambas pérdidas.
        fig.suptitle(arquitectura, fontsize=15)
        leyenda = {}

        for ax, (metrica, titulo) in zip(axes.flat, METRICAS):
            for lr, datos in datos_arquitectura.groupby("lr", sort=True):
                if metrica not in datos:
                    continue
                # Entrenamiento y validación están en registros distintos.
                # Se filtra cada métrica por separado, sin rellenar ni interpolar.
                curva = datos[["epoch", metrica]].dropna().sort_values("epoch")
                if curva.empty:
                    continue
                linea, = ax.plot(curva["epoch"], curva[metrica],
                                 color=colores[lr], label=f"LR = {lr:g}", linewidth=1.6)
                leyenda[lr] = linea

            ax.set_title(titulo)
            ax.set_xlabel("Época")
            ax.grid(alpha=0.3)
            if not ax.lines:
                ax.text(0.5, 0.5, "Sin datos", ha="center", va="center",
                        transform=ax.transAxes)
                print(f"Aviso: {arquitectura} no tiene registros de {metrica}.")

        tasas = sorted(leyenda)
        fig.legend([leyenda[lr] for lr in tasas], [f"LR = {lr:g}" for lr in tasas],
                   loc="lower center", ncol=min(3, len(tasas)), fontsize=10)
        fig.tight_layout(rect=[0, 0.06, 1, 0.95])
        destino = output_dir / f"{arquitectura}.png"
        fig.savefig(destino, dpi=300)
        plt.close(fig)
        print(f"Guardada: {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir", type=Path,
                        help="Carpeta que contiene baseline_lr_..., mean_layer_..._lr_..., etc.")
    args = parser.parse_args()
    datos = leer_historiales(args.pilot_dir)
    dibujar(datos, args.pilot_dir / "figuras_por_arquitectura")
