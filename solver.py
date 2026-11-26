#Modelo de la cadena de cubos e integrador Runge-Kutta de cuarto orden
import numpy as np

def derivadas(T, gam):
    """dT/dt = gam * sum_j (Tj - Ti) para todos los cubos a la vez.

    Se calcula la diferencia entre vecinos de cada contacto, d[i] = T[i+1]-T[i].
    El contacto i entrega d[i] al cubo i y extrae d[i] del cubo i+1, de modo que los interiores resultan gam*(T[i-1] - 2T[i] + T[i+1]) y los extremos gam*(T1-T0) y gam*(T[N-2]-T[N-1])"""
    T = np.asarray(T, dtype=float)
    d = np.diff(T)
    dT = np.zeros_like(T)
    dT[:-1] += d
    dT[1:] -= d
    return gam * dT


def matriz_sistema(n):   #Matriz A tal que dT/dt = gam * A @ T (laplaciano con extremos aislados)

    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i] -= 1.0
        A[i, i + 1] += 1.0
        A[i + 1, i + 1] -= 1.0
        A[i + 1, i] += 1.0
    return A


def rk4(T0, gam, h, t_final):
    """Integra con RK4 de paso fijo h. Devuelve (t, T) con T de forma (pasos+1, N).

    En cada etapa las derivadas de todos los cubos se evaluan desde el mismo vector de temperaturas de esa etapa."""
    T0 = np.asarray(T0, dtype=float)
    if T0.ndim != 1 or T0.size < 2 or not np.all(np.isfinite(T0)):
        raise ValueError("T0 debe ser un vector finito con al menos 2 cubos")
    if h <= 0 or t_final <= 0 or gam <= 0:
        raise ValueError("h, t_final y gamma deben ser positivos")
    n_pasos = int(round(t_final / h))
    if abs(n_pasos * h - t_final) > 1e-9 * t_final:
        raise ValueError("t_final debe ser multiplo entero del paso h")

    T = np.empty((n_pasos + 1, T0.size))
    T[0] = T0
    for m in range(n_pasos):
        y = T[m]
        k1 = derivadas(y, gam)
        k2 = derivadas(y + 0.5 * h * k1, gam)
        k3 = derivadas(y + 0.5 * h * k2, gam)
        k4 = derivadas(y + h * k3, gam)
        T[m + 1] = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(T[m + 1])):
            raise RuntimeError("Temperatura no finita en el paso %d" % (m + 1))
    t = np.arange(n_pasos + 1) * h
    return t, T


def solucion_exacta(T0, gam, t):
    """Solucion exacta del mismo sistema lineal por descomposicion espectral.
    Sirve solo para medir el error temporal de RK4 (no es parte del metodo)."""
    T0 = np.asarray(T0, dtype=float)
    w, V = np.linalg.eigh(matriz_sistema(T0.size))
    coef = V.T @ T0
    t = np.asarray(t, dtype=float)
    return (np.exp(gam * np.outer(t, w)) * coef) @ V.T, w
