# Robust Singularity Handling in Operational Space Control

This repository contains the numerical simulation and technical audit for the singularity handling methodology proposed by W. Chong, M. Jorda, and O. Khatib. The framework is validated using a 6-DOF Unimation PUMA 560 serial manipulator.

**Authors:** Ricardo Muñoz & Allan Rodríguez  
**Course:** MCTG1021 - Mobile and Articulated Robots  
**Institution:** Escuela Superior Politécnica del Litoral (ESPOL)

## 📌 Project Overview
When a robotic manipulator approaches a kinematic singularity, traditional Moore-Penrose pseudo-inverse controllers demand infinite joint velocities, causing system instability. This project evaluates an adaptive polynomial attenuation function that safely restricts joint velocities by damping the control command exclusively along degenerate spatial axes.

## ⚙️ Prerequisites
To run these simulations, you need Python 3.8+ and the following libraries:
```bash
pip install numpy matplotlib roboticstoolbox-python spatialmath-python
```

## 🚀 How to Run the Simulations

## 🧠 Core Engine (Not Executable)

**`singularity_handler.py`**
This file is the mathematical backbone of the project and is not meant to be executed directly. It is imported by the scenario scripts to:
* Compute the system Jacobian matrix.
* Perform real-time Singular Value Decomposition (SVD).
* Calculate the dynamically damped pseudo-inverse using the cubic Hermite weighting polynomial $\eta$.

**1. To observe the failure of classical kinematics:**
```bash
python escenario_A_fallo.py
```
This will open a 3D plot and generate a dashboard showing the velocity explosion.

**2. To observe the robust singularity handling:**
```bash
python escenario_B_chong.py
```
This will execute the same trajectory, but the joint velocities will remain safely bounded within physical limits.

**3. To generate the final comparative analysis:**
```bash
python generate_comparative_plot.py
```
This generates the benchmark plots comparing both control schemes.
