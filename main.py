#Cadena de cubos: ejecuta ambos pasos, verificaciones y graficos.
#Uso:  python main.py          (genera la carpeta salida/)
import os
import numpy as np
#Importo el codigo de los otros archivos .py
import parametros as P
import solver as S
import graphics as G

CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "salida")
lineas =[]


def prit(texto=""):    #Imprime y guarda la linea en resultados.txt

    print(texto)
    lineas.append(texto)


def main():
    n = P.N
    gam = P.gamma()
    T0 = P.temperaturas_iniciales(n)
    capac = P.RHO * P.CP * P.LADO**3          # rho Cp l^3, J/K por cubo
    t_eq = T0.mean()                          # equilibrio esperado, K

    prit("PARAMETROS")
    prit("  N = %d, gamma = %.6f 1/s, rho Cp l^3 = %.4f J/K" % (n, gam, capac))
    prit("  Temperatura de equilibrio esperada Teq = %.4f K" % t_eq)

    #Comprobacion del modelo vectorizado contra las ecuaciones (5) y (6)
    T_prueba = np.random.default_rng(0).uniform(250, 600, n)
    ref = np.empty(n)
    ref[0] = gam * (T_prueba[1] - T_prueba[0])
    ref[-1] = gam * (T_prueba[-2] - T_prueba[-1])
    for i in range(1, n - 1):
        ref[i] = gam * (T_prueba[i-1] - 2*T_prueba[i] + T_prueba[i+1])
    prit("  Verificacion de derivadas (vectorizado vs ecs. 5-6): max dif = %.2e K/s"
          % np.max(np.abs(S.derivadas(T_prueba, gam) - ref)))
    prit("  Verificacion vs matriz del sistema: max dif = %.2e K/s"
          % np.max(np.abs(S.derivadas(T_prueba, gam) - gam * S.matriz_sistema(n) @ T_prueba)))

    #Integracion con cada paso
    res = {}
    for h in P.PASOS:
        try:
            res[h] = S.rk4(T0, gam, h, P.T_FINAL)
        except (ValueError, RuntimeError) as e:
            prit("ERROR con h = %g s: %s. Resultados no validos." % (h, e))
            return
    h_gr, h_fi = max(P.PASOS), min(P.PASOS)

    #Comparacion en instantes comunes (cada h_grueso)
    salto = int(round(h_gr / h_fi))
    t_com = res[h_gr][0]
    dif_t = np.max(np.abs(res[h_gr][1] - res[h_fi][1][::salto]), axis=1)
    m_max = int(np.argmax(dif_t))
    dif_ij = np.abs(res[h_gr][1] - res[h_fi][1][::salto])
    cubo_max = int(np.argmax(dif_ij[m_max]))
    prit()
    prit("COMPARACION DE PASOS (instantes comunes cada %g s, %d instantes)" % (h_gr, len(t_com)))
    prit("  max|T(%g) - T(%g)| = %.3e K  (t = %.1f s, cubo %d)"
          % (h_gr, h_fi, dif_t[m_max], t_com[m_max], cubo_max))
    prit("  Diferencia en t = %g s: %.3e K" % (P.T_FINAL, dif_t[-1]))

    #Error frente a la solucion exacta del mismo modelo lineal
    errores, t_err = {}, {}
    for h in P.PASOS:
        t, T = res[h]
        ex, w = S.solucion_exacta(T0, gam, t)
        errores[h] = np.max(np.abs(T - ex), axis=1)
        t_err[h] = t
        prit("  Error RK4 vs solucion exacta, h = %g s: max = %.3e K, en t_final = %.3e K"
              % (h, errores[h].max(), errores[h][-1]))
    prit("  Cociente de errores maximos (h grueso / h fino) = %.2f (RK4 teorico: 16)"
          % (errores[h_gr].max() / errores[h_fi].max()))

    #Energia y temperatura media
    dU = {h: capac * np.sum(res[h][1] - T0, axis=1) for h in P.PASOS}
    prit()
    prit("CONSERVACION")
    for h in P.PASOS:
        Tm = res[h][1].mean(axis=1)
        prit("  h = %g s: max|Tmedia - Teq| = %.3e K, max|dU| = %.3e J" %
              (h, np.max(np.abs(Tm - t_eq)), np.max(np.abs(dU[h]))))

    #Estado final y equilibrio
    prit()
    prit("ESTADO FINAL (t = %g s, h = %g s)" % (P.T_FINAL, h_fi))
    Tf = res[h_fi][1][-1]
    prit("  T_min = %.4f K (cubo %d), T_max = %.4f K (cubo %d), dispersion = %.4f K"
          % (Tf.min(), np.argmin(Tf), Tf.max(), np.argmax(Tf), Tf.max() - Tf.min()))
    prit("  max|Ti - Teq| = %.4f K; media final = %.6f K" % (np.max(np.abs(Tf - t_eq)), Tf.mean()))
    dev0 = np.max(np.abs(T0 - t_eq))
    prit("  Desviacion maxima inicial = %.2f K; final/inicial = %.4f" %
          (dev0, np.max(np.abs(Tf - t_eq)) / dev0))

    #Escala de tiempo del modo mas lento y tiempo de uniformidad (solucion exacta del modelo)
    w_lento = np.sort(np.abs(w))[1]
    tau = 1.0 / (gam * w_lento)
    prit("  Modo mas lento: tau1 = %.1f s; exp(-t_final/tau1) = %.4f" % (tau, np.exp(-P.T_FINAL / tau)))
    t_largo = np.arange(0.0, 10 * tau, 1.0)
    ex_l, _ = S.solucion_exacta(T0, gam, t_largo)
    desv = np.max(np.abs(ex_l - t_eq), axis=1)
    for tol in (10.0, 1.0):
        idx = np.where(desv < tol)[0]
        txt = "%.0f s" % t_largo[idx[0]] if idx.size else "no alcanzado en %.0f s" % t_largo[-1]
        prit("  Tiempo (solucion exacta del modelo) para max|Ti - Teq| < %g K: %s" % (tol, txt))

    #Sentido del flujo (positivo hacia indices crecientes), q = k/l (Ti - Ti+1)
    prit()
    prit("FLUJO SUPERFICIAL q (W/m^2), positivo hacia indices crecientes")
    contactos = sorted(set([0, n // 2 - 1, n - 2]))
    for ti in (0.0, 10.0, P.T_FINAL):
        m = int(round(ti / h_fi))
        q = P.K / P.LADO * (res[h_fi][1][m, :-1] - res[h_fi][1][m, 1:])
        prit("  t = %5.1f s: " % ti + ", ".join("contacto %d-%d: %+.3e" % (c, c + 1, q[c]) for c in contactos))

    #Tabla de comparacion
    sel = [0, n // 2, n - 1]
    prit()
    prit("TABLA DE PASOS")
    cab = "  h (s) | pasos | " + " | ".join("T_%d(tf) (K)" % c for c in sel) + " | Tmedia(tf) (K) | max|dU| (J) | max err exacta (K)"
    prit(cab)
    for h in P.PASOS:
        t, T = res[h]
        prit("  %5.2f | %5d | " % (h, len(t) - 1) + " | ".join("%11.6f" % T[-1, c] for c in sel)
              + " | %13.6f | %11.3e | %.3e" % (T[-1].mean(), np.max(np.abs(dU[h])), errores[h].max()))

    #Graficos
    cubos = sorted(set([0, 1, n // 4, n // 2, n - 2, n - 1]))
    instantes = [P.T_FINAL * f for f in (0.0, 0.025, 0.1, 0.25, 0.5, 1.0)]
    rutas = [
        G.grafico_temporal(res, cubos, CARPETA),
        G.grafico_perfiles(res[h_fi][0], res[h_fi][1], h_fi, instantes, t_eq, CARPETA),
        G.grafico_conservacion(res, dU, t_eq, CARPETA),
        G.grafico_errores(t_com, dif_t, t_err, errores, CARPETA),
    ]
    #Perfiles tabulados (para el informe)
    prit()
    prit("TEMPERATURAS DE CUBOS SELECCIONADOS (h = %g s)" % h_fi)
    prit("  t (s) | " + " | ".join("T_%d" % c for c in cubos))
    for ti in instantes:
        m = int(round(ti / h_fi))
        prit("  %6.1f | " % ti + " | ".join("%8.3f" % res[h_fi][1][m, c] for c in cubos))
    prit()
    prit("Graficos guardados en: " + ", ".join(os.path.basename(r) for r in rutas))
    with open(os.path.join(CARPETA, "resultados.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


if __name__ == "__main__":
    main()
