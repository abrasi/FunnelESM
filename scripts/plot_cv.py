"""Dibuja los historiales de los cinco folds, con una figura por arquitectura."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Guarda PNG sin necesitar una pantalla en el servidor.
import matplotlib.pyplot as plt
import pandas as pd


METRICAS = [
    ("loss", "Pérdida de entrenamiento"),
    ("eval_loss", "Pérdida de validación interna"),
    ("eval_macro_f1", "Macro-F1 de validación interna"),
    ("eval_micro_f1", "Micro-F1 de validación interna"),
    ("eval_jaccard", "Jaccard de validación interna"),
    ("eval_accuracy", "Accuracy de validación interna"),
]


def leer_historiales(resultados_dir):
    # Admite la raíz de la campaña o directamente una carpeta como baseline/.
    archivos = sorted(resultados_dir.glob("*/fold_[0-4]/epoch_history.json"))
    if not archivos:
        archivos = sorted(resultados_dir.glob("fold_[0-4]/epoch_history.json"))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos arquitectura/fold_*/epoch_history.json "
            f"ni fold_*/epoch_history.json en {resultados_dir}"
        )

    filas = []
    for archivo in archivos:
        arquitectura = archivo.parent.parent.name
        fold = int(archivo.parent.name.split("_")[1])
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
                filas.append({"arquitectura": arquitectura, "fold": fold,
                              "epoch": registro["epoch"], **metricas})

    if not filas:
        raise ValueError("Los historiales no contienen métricas por época.")
    return pd.DataFrame(filas)


def dibujar(df, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    paleta = plt.get_cmap("tab10")
    colores = {fold: paleta(fold) for fold in range(5)}

    for arquitectura, datos_arquitectura in df.groupby("arquitectura", sort=False):
        faltan = sorted(set(range(5)) - set(datos_arquitectura["fold"].unique()))
        if faltan:
            print(f"Aviso: {arquitectura} no tiene historial para los folds {faltan}.")

        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        axes[0, 1].sharey(axes[0, 0])  # Misma escala para comparar ambas pérdidas.
        fig.suptitle(f"{arquitectura} - CV", fontsize=15)
        leyenda = {}

        for ax, (metrica, titulo) in zip(axes.flat, METRICAS):
            for fold, datos in datos_arquitectura.groupby("fold", sort=True):
                if metrica not in datos:
                    continue
                # Entrenamiento y validación están en registros distintos.
                curva = datos[["epoch", metrica]].dropna().sort_values("epoch")
                if curva.empty:
                    continue
                linea, = ax.plot(curva["epoch"], curva[metrica],
                                 color=colores[fold], label=f"Fold {fold}", linewidth=1.6)
                leyenda[fold] = linea

            ax.set_title(titulo)
            ax.set_xlabel("Época")
            ax.grid(alpha=0.3)
            if not ax.lines:
                ax.text(0.5, 0.5, "Sin datos", ha="center", va="center",
                        transform=ax.transAxes)
                print(f"Aviso: {arquitectura} no tiene registros de {metrica}.")

        folds = sorted(leyenda)
        fig.legend([leyenda[fold] for fold in folds], [f"Fold {fold}" for fold in folds],
                   loc="lower center", ncol=len(folds), fontsize=10)
        fig.tight_layout(rect=[0, 0.06, 1, 0.95])
        destino = output_dir / f"{arquitectura}.png"
        fig.savefig(destino, dpi=300)
        plt.close(fig)
        print(f"Guardada: {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resultados_dir", type=Path,
                        help="Raíz con baseline/, mean_layer_.../, etc., o una sola arquitectura.")
    args = parser.parse_args()
    datos = leer_historiales(args.resultados_dir)
    dibujar(datos, args.resultados_dir / "figuras_cv_por_arquitectura")
