"""Parametros fisicos, numericos y condiciones iniciales de la cadena de cubos.
Todas las magnitudes estan en unidades SI (temperaturas en kelvin)"""

import numpy as np

#Parametros
N = 20                 # numero de cubos (variable modificable)
RHO = 8933.0           # densidad, kg/m^3
CP = 385.0             # capacidad especifica, J/(kg K)
K = 401.0              # conductividad termica, W/(m K)
LADO = 0.05            # lado del cubo, m
T_FINAL = 400.0        # tiempo final, s
PASOS = (0.5, 0.25)    # pasos temporales comparados, s

#Condiciones iniciales, K
T_EXTREMO_IZQ = 373.15   # cubo 0
T_EXTREMO_DER = 573.15   # cubo N-1
T_INTERIOR = 273.15      # cubos 1 al N-2


def gamma():   #Coeficiente gamma = k / (rho Cp l^2), en 1/s
    return K / (RHO * CP * LADO**2)


def temperaturas_iniciales(n=N):   #Vector de temperaturas iniciales (K) para una cadena de n >= 2 cubos
    if int(n) != n or n < 2:
        raise ValueError("N debe ser un entero mayor o igual que 2")
    n = int(n)
    T = np.full(n, T_INTERIOR, dtype=float)
    T[0] = T_EXTREMO_IZQ
    T[-1] = T_EXTREMO_DER
    return T
