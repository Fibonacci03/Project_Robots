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
