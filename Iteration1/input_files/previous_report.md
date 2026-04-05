

Iteration 0:
**Dataset & System**: 3D fluid flow on a periodic box ($L=1$, $128^3$ grid). 10 time slices. Variables: velocity $\mathbf{u}=(u,v,w)$ and density $\rho$.
**Preprocessing**: Defined density perturbation $\rho' = \rho - 1.0$ (mean $\rho \approx 1.0$, $\sigma_\rho \approx 0.002$). Primary fields ($u, v, w, \rho'$) were globally standardized (mean 0, std 1) before derivative computation.
**Temporal Derivatives**: Computed $\partial_t$ via 2nd-order local polynomial regression across 10 slices per grid point. Validated at smooth and sharp gradient locations (RMSE $\sim 10^{-3}$ to $10^{-2}$); method mitigates noise from temporal sparsity.
**Spatial Derivatives**: Benchmarked Spectral (FFT) vs. WENO5. Spectral method selected for all derivatives due to lower divergence error ($\nabla \cdot \mathbf{u}$ RMS: 0.5914 Spectral vs 0.5934 WENO5).
**Physical Parameters**: Kinematic viscosity estimated at $\nu \approx 1.972 \times 10^{-7}$ via linear regression of $\partial_t \mathbf{u}$ vs $\nabla^2 \mathbf{u}$.
**Momentum Residuals**: Analysis of $R = \partial_t \mathbf{u} + (\mathbf{u} \cdot \nabla)\mathbf{u} - \nu \nabla^2 \mathbf{u}$ revealed coherent, non-random spatial structures, confirming the dominant role of an unmeasured pressure gradient $\nabla p$.
**Feature Library ($\mathbf{\Theta}$)**: 26 candidate terms generated for sparse regression:
- **Linear/Non-linear**: Constant, advection $(\mathbf{u} \cdot \nabla)\mathbf{u}$, viscous $\nabla^2 \mathbf{u}$.
- **Pressure/Buoyancy Proxies**: $\nabla \rho'$, $\nabla |\mathbf{u}|^2$, $\nabla (\rho'^2)$, $\nabla (\nabla \cdot \mathbf{u})$.
- **Cross-terms**: $u_i \rho'$, $\rho' \nabla \mathbf{u}$.
**Constraints & Status**: All features in $\mathbf{\Theta}$ are independently standardized (mean 0, std 1). Target vectors $\dot{u}, \dot{v}, \dot{w}$ and matrix $\mathbf{\Theta}$ are prepared for sparse regression (e.g., SINDy). The extreme temporal sparsity (10 slices) remains the primary source of uncertainty.
        