import numpy as np
import roboticstoolbox as rtb
import matplotlib.pyplot as plt

print("🚀 Iniciando Simulación Escenario A (Control Tradicional - Fallo)...")

# 1. Instanciar robot
robot = rtb.models.DH.Puma560()
q_init = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) 

dt = 0.02
t = np.arange(0, 3.0, dt)
N = len(t)
v_cartesian = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])

# Contenedores de auditoría
q_history = np.zeros((N, 6))
qdot_history = np.zeros((N, 6))
manipulability_history = np.zeros(N)
min_singular_value_history = np.zeros(N)

q_current = q_init.copy()

# Bucle de simulación
for i in range(N):
    q_history[i, :] = q_current
    J = robot.jacob0(q_current)
    
    manipulability_history[i] = robot.manipulability(q_current, method='yoshikawa')
    U, S, Vt = np.linalg.svd(J)
    min_singular_value_history[i] = np.min(S)
    
    try:
        J_pinv = np.linalg.pinv(J)
        qdot = J_pinv @ v_cartesian
    except np.linalg.LinAlgError:
        qdot = np.zeros(6)
        
    qdot_history[i, :] = qdot
    q_current = q_current + qdot * dt

# 2. Primero: Generar y mostrar gráficas estáticas
print("📊 Generando gráficas de diagnóstico... Cierra la ventana para continuar a la animación.")
fig, axs = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

for j in range(6):
    axs[0].plot(t, qdot_history[:, j], label=f'Articulación {j+1}')
axs[0].set_ylabel(r'Velocidad Articular $\dot{q}$ (rad/s)')
axs[0].set_title('Escenario de Fallo: Divergencia de Velocidades Articulares')
axs[0].grid(True)
axs[0].legend(loc='upper right', fontsize='small')

axs[1].plot(t, manipulability_history, 'r-', linewidth=2)
axs[1].set_ylabel('Índice de Manipulabilidad (w)')
axs[1].set_title('Caída del Índice de Manipulabilidad de Yoshikawa')
axs[1].grid(True)

axs[2].plot(t, min_singular_value_history, 'g-', linewidth=2)
axs[2].axhline(y=0.1, color='k', linestyle='--', label=r'Umbral Vecindad $\lambda_{min}$')
axs[2].set_xlabel('Tiempo (s)')
axs[2].set_ylabel(r'Mínimo Valor Singular $\sigma_{min}$')
axs[2].set_title('Aproximación al Límite Singularity Domain D(q)')
axs[2].grid(True)
axs[2].legend()

plt.tight_layout()
plt.show(block=True)  # El código se detiene aquí hasta que el usuario cierre la ventana

# 3. Segundo: Animación 3D que se repite 2 veces y se cierra sola
print("🎬 Iniciando animación 3D (Se repetirá 2 veces y se cerrará automáticamente)...")

# Concatenamos el historial para reproducir 2 ciclos consecutivos
q_history_repeat = np.vstack((q_history, q_history))

# Iniciar animación sin bloquear
robot.plot(q_history_repeat, backend='pyplot', dt=dt, block=False)

# Tiempo exacto de las 2 repeticiones
tiempo_total = (N * dt) * 2
plt.pause(tiempo_total + 0.5)

# Cierre automático de la animación
plt.close('all')
print("✅ Animación finalizada de forma automática.")