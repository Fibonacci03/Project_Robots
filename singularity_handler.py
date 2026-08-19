import numpy as np

class ChongSingularityHandler:
    """
    Módulo con la clase del Algoritmo de Chong et al. (Stanford)
    para el manejo de singularidades cinemáticas.
    """
    def __init__(self, sigma_threshold=0.1, v_max=2.0, lambda_max=0.1):
        self.sigma_threshold = sigma_threshold  # Umbral para el dominio D(q)
        self.v_max = v_max                      # Límite de velocidad articular seguro
        self.lambda_max = lambda_max            # Parámetro máximo de amortiguamiento

    def smooth_scaling(self, x):
        """Función de atenuación polinomial suave w_beta(x)"""
        if x >= 1.0:
            return 1.0
        elif x <= 0.0:
            return 0.0
        else:
            return 3.0 * (x**2) - 2.0 * (x**3)

    def compute_damped_velocity(self, J, v_cartesian):
        """
        Calcula las velocidades articulares aplicando el amortiguamiento
        adaptativo proporcional a (1 - eta).
        """
        # Descomposición SVD
        U, S, Vt = np.linalg.svd(J)
        sigma_min = np.min(S)
        
        # Factor de atenuación suave
        x = sigma_min / self.sigma_threshold
        eta = self.smooth_scaling(x)
        
        # Amortiguamiento proporcional
        lambda_sq = ((1.0 - eta)**2) * self.lambda_max
        
        # Inversa amortiguada (Damped Least-Squares)
        J_damped = J.T @ np.linalg.inv(J @ J.T + lambda_sq * np.eye(6))
        qdot = J_damped @ v_cartesian
        
        # Saturación suave de seguridad
        max_val = np.max(np.abs(qdot))
        if max_val > self.v_max:
            qdot = (qdot / max_val) * self.v_max
            
        return qdot, eta, sigma_min