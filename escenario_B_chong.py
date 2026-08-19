import numpy as np
import roboticstoolbox as rtb
import matplotlib.pyplot as plt
from singularity_handler import ChongSingularityHandler

print("🚀 Iniciando Simulación Escenario B (Algoritmo Chong et al.)...")

# 1. Instanciar robot
robot = rtb.models.DH.Puma560()
q_init = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) 

dt = 0.02
t = np.arange(0, 3.0, dt)
N = len(t)
v_cartesian = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])

handler = ChongSingularityHandler(sigma_threshold=0.1, v_max=2.0)

# Matrices de auditoría
q_history_B = np.zeros((N, 6))
qdot_history_B = np.zeros((N, 6))
manipulability_history_B = np.zeros(N)
min_singular_value_history_B = np.zeros(N)
eta_history_B = np.zeros(N)

q_current = q_init.copy()

# Bucle de simulación
for i in range(N):
    q_history_B[i, :] = q_current
    J = robot.jacob0(q_current)
    manipulability_history_B[i] = robot.manipulability(q_current, method='yoshikawa')
    
    qdot, eta, sigma_min = handler.compute_damped_velocity(J, v_cartesian)
    
    qdot_history_B[i, :] = qdot
    eta_history_B[i] = eta
    min_singular_value_history_B[i] = sigma_min
    
    q_current = q_current + qdot * dt

# 2. Primero: Generar y mostrar gráficas estáticas
print("📊 Generando gráficas de diagnóstico... Cierra la ventana para continuar a la animación.")
fig, axs = plt.subplots(4, 1, figsize=(9, 11), sharex=True)

for j in range(6):
    axs[0].plot(t, qdot_history_B[:, j], label=f'Articulación {j+1}')
axs[0].set_ylabel(r'$\dot{q}$ (rad/s)')
axs[0].set_title('Escenario B (Chong et al.): Velocidades Articulares Estables')
axs[0].grid(True)
axs[0].legend(loc='upper right', fontsize='small')

axs[1].plot(t, eta_history_B, 'm-', linewidth=2)
axs[1].set_ylabel(r'Factor $\eta_i$')
axs[1].set_title(r'Atenuación Suave $w_\beta(x)$ en la Vecindad Singular')
axs[1].grid(True)

axs[2].plot(t, manipulability_history_B, 'r-', linewidth=2)
axs[2].set_ylabel('Manipulabilidad (w)')
axs[2].set_title('Índice de Manipulabilidad de Yoshikawa')
axs[2].grid(True)

axs[3].plot(t, min_singular_value_history_B, 'g-', linewidth=2)
axs[3].axhline(y=0.1, color='k', linestyle='--', label=r'Umbral $\sigma_{threshold}$')
axs[3].set_xlabel('Tiempo (s)')
axs[3].set_ylabel(r'$\sigma_{min}$')
axs[3].set_title('Trayectoria del Menor Valor Singular')
axs[3].grid(True)
axs[3].legend()

plt.tight_layout()
plt.show(block=True)  # El código se detiene aquí hasta que el usuario cierre la ventana

# 3. Segundo: Animación 3D que se repite 2 veces y se cierra sola
print("🎬 Iniciando animación 3D (Se repetirá 2 veces y se cerrará automáticamente)...")

# Concatenamos el historial para reproducir 2 ciclos consecutivos
q_history_repeat_B = np.vstack((q_history_B, q_history_B))

# Iniciar animación sin bloquear
robot.plot(q_history_repeat_B, backend='pyplot', dt=dt, block=False)

# Tiempo exacto de las 2 repeticiones
tiempo_total = (N * dt) * 2
plt.pause(tiempo_total + 0.5)

# Cierre automático de la animación
plt.close('all')
print("✅ Animación finalizada de forma automática.")