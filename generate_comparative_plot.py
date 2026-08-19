import numpy as np
import roboticstoolbox as rtb
import matplotlib.pyplot as plt
from singularity_handler import ChongSingularityHandler

print("🚀 Generando Gráfica Comparativa A vs B...")

robot = rtb.models.DH.Puma560()
q_init = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
dt = 0.02
t = np.arange(0, 3.0, dt)
N = len(t)
v_cartesian = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])

qdot_A = np.zeros((N, 6))
w_A = np.zeros(N)

qdot_B = np.zeros((N, 6))
w_B = np.zeros(N)

handler = ChongSingularityHandler(sigma_threshold=0.1, v_max=2.0)

# Escenario A
q_curr_A = q_init.copy()
for i in range(N):
    J = robot.jacob0(q_curr_A)
    w_A[i] = robot.manipulability(q_curr_A, method='yoshikawa')
    try:
        qdot = np.linalg.pinv(J) @ v_cartesian
    except np.linalg.LinAlgError:
        qdot = np.zeros(6)
    qdot_A[i, :] = qdot
    q_curr_A += qdot * dt

# Escenario B
q_curr_B = q_init.copy()
for i in range(N):
    J = robot.jacob0(q_curr_B)
    w_B[i] = robot.manipulability(q_curr_B, method='yoshikawa')
    qdot, _, _ = handler.compute_damped_velocity(J, v_cartesian)
    qdot_B[i, :] = qdot
    q_curr_B += qdot * dt

# Figura comparativa
fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

axs[0].plot(t, qdot_A[:, 2], 'r--', linewidth=1.8, label=r'Control Tradicional ($\dot{q}_3$ Divergente)')
axs[0].plot(t, qdot_B[:, 2], 'b-', linewidth=2.0, label=r'Chong et al. ($\dot{q}_3$ Acotado)')
axs[0].set_ylabel(r'Velocidad Articular $\dot{q}_3$ (rad/s)')
axs[0].set_title('Comparativa de Estabilidad: Velocidad en la Articulación del Codo')
axs[0].grid(True)
axs[0].legend(loc='upper right')

axs[1].plot(t, w_A, 'r--', linewidth=1.8, label='Control Tradicional (Inestable/Oscilatorio)')
axs[1].plot(t, w_B, 'b-', linewidth=2.0, label='Chong et al. (Transición Suave)')
axs[1].set_xlabel('Tiempo (s)')
axs[1].set_ylabel('Índice de Manipulabilidad (w)')
axs[1].set_title('Evolución del Índice de Manipulabilidad de Yoshikawa')
axs[1].grid(True)
axs[1].legend(loc='upper right')

plt.tight_layout()
plt.savefig('comparativa_final_chong_vs_tradicional.png', dpi=300)
print("✅ Imagen 'comparativa_final_chong_vs_tradicional.png' guardada con éxito.")
plt.show()