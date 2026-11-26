#Graficos de la simulacion (guardado como .PNG en la carpeta de salida)
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # para ejecutar sin pantalla
import matplotlib.pyplot as plt


def guardarg(fig, carpeta, nombre):
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, nombre)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)
    return ruta


def grafico_temporal(res, cubos, carpeta):   #Temperatura vs tiempo de cubos seleccionados (ambos pasos)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    h_fino = min(res)
    h_grueso = max(res)
    for c in cubos:
        linea, = ax.plot(res[h_fino][0], res[h_fino][1][:, c], lw=1.6,
                         label="Cubo %d" % c)
        ax.plot(res[h_grueso][0][::40], res[h_grueso][1][::40, c], "o", ms=3,
                color=linea.get_color(), mfc="none")
    ax.plot([], [], "k-", label="h = %g s" % h_fino)
    ax.plot([], [], "ko", mfc="none", ms=3, label="h = %g s (cada 20 s)" % h_grueso)
    ax.set_xlabel("Tiempo $t$ (s)")
    ax.set_ylabel("Temperatura $T_i$ (K)")
    ax.set_title("Evolución temporal de cubos seleccionados")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    return guardarg(fig, carpeta, "temperaturas_tiempo.png")


def grafico_perfiles(t, T, h, instantes, t_eq, carpeta):   #Perfil T_i para varios instantes y la temperatura de equilibrio
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    i = np.arange(T.shape[1])
    for ti in instantes:
        m = int(round(ti / h))
        ax.plot(i, T[m], "o-", ms=3, lw=1.2, label="$t$ = %g s" % t[m])
    ax.axhline(t_eq, color="k", ls="--", lw=1, label="$T_{eq}$ = %.2f K" % t_eq)
    ax.set_xlabel("Índice del cubo $i$")
    ax.set_ylabel("Temperatura $T_i$ (K)")
    ax.set_title("Perfiles de temperatura de la cadena (h = %g s)" % h)
    ax.set_xticks(i[::2])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    return guardarg(fig, carpeta, "perfiles_cadena.png")



def grafico_conservacion(res, dU, t_media, carpeta):    #Temperatura media y variacion de energia vs tiempo
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for h in sorted(res, reverse=True):
        t, T = res[h]
        a1.plot(t, T.mean(axis=1), label="h = %g s" % h)
        a2.plot(t, dU[h], label="h = %g s" % h)
    a1.axhline(t_media, color="k", ls="--", lw=1, label="$T_{eq}$")
    a1.set_xlabel("Tiempo $t$ (s)")
    a1.set_ylabel("Temperatura media $\\bar{T}$ (K)")
    a1.set_title("Temperatura media")
    a2.set_xlabel("Tiempo $t$ (s)")
    a2.set_ylabel("$\\Delta U$ (J)")
    a2.set_title("Variación de energía interna")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    a1.ticklabel_format(useOffset=False)
    return guardarg(fig, carpeta, "conservacion.png")


def grafico_errores(t_com, dif, t_err, errores, carpeta):    #Diferencia entre pasos y error frente a la solucion exacta del modelo
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.semilogy(t_com[1:], np.maximum(dif[1:], 1e-18),
                label="$\\max_i|T_i^{(0.5)}-T_i^{(0.25)}|$")
    for h in sorted(errores, reverse=True):
        ax.semilogy(t_err[h][1:], np.maximum(errores[h][1:], 1e-18),
                    ls="--", label="error vs. exacta, h = %g s" % h)
    ax.set_xlabel("Tiempo $t$ (s)")
    ax.set_ylabel("Diferencia máxima de temperatura (K)")
    ax.set_title("Comparación de pasos temporales")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    return guardarg(fig, carpeta, "errores_pasos.png")
