**Step 1: Data Preparation and Normalization**

Our first task is to prepare the raw data for derivative computations and feature generation.

*   **1.1 Variable Identification:** Clearly label the variables. Based on the EDA, Variable 0, 1, and 2 are the velocity components $u, v, w$ respectively. Variable 3 is the density $\rho$.
*   **1.2 Density Normalization:** The density field $\rho$ has a mean of 1.0 and very small fluctuations. To ensure its contribution is not suppressed in subsequent modeling, we will create a normalized density perturbation field: $\rho' = \rho - 1.0$.
*   **1.3 Feature Standardization:** To prevent numerical conditioning issues and ensure all features contribute equally to regression-based equation discovery, we will standardize all primary fields ($u, v, w, \rho'$). This initial standardization applies to the *raw input fields* before any derivative computations. This involves subtracting the mean and dividing by the standard deviation for each field across all spatial points and time slices. Store the mean and standard deviation for each field for potential inverse transformation later.

**Step 2: Spatial Derivative Computation - Spectral Method**

Given the periodic boundary conditions, spectral methods offer high accuracy for derivatives. We will use this as our primary method for second derivatives and as a benchmark for first derivatives.

*   **2.1 Implementation:** For each variable ($u, v, w, \rho'$) and each time slice, compute the first and second spatial derivatives along each Cartesian direction ($x, y, z$) using Fast Fourier Transforms (FFTs).
    *   Transform the spatial field to Fourier space.
    *   Multiply by $i k_x$, $i k_y$, $i k_z$ for first derivatives, and $-k_x^2$, $-k_y^2$, $-k_z^2$ for second derivatives, where $k$ are the wavenumbers. When computing derivatives in Fourier space, ensure correct handling of the Nyquist frequency component (e.g., setting its derivative to zero for real-valued functions or using appropriate shifting conventions).
    *   Inverse transform back to real space.
*   **2.2 Operator Calculation:** From these basic derivatives, construct the necessary vector operators:
    *   Gradient of scalar fields: $\nabla u = (\partial u/\partial x, \partial u/\partial y, \partial u/\partial z)$ (and similarly for $v, w, \rho'$).
    *   Divergence of velocity: $\nabla \cdot \mathbf{u} = \partial u/\partial x + \partial v/\partial y + \partial w/\partial z$.
    *   Laplacian of vector fields: $\nabla^2 \mathbf{u} = (\nabla^2 u, \nabla^2 v, \nabla^2 w)$.
    *   Advection term: $(\mathbf{u} \cdot \nabla) \mathbf{u} = (u \partial u/\partial x + v \partial u/\partial y + w \partial u/\partial z, \dots)$.

**Step 3: Spatial Derivative Computation - WENO Scheme**

The EDA highlighted numerous sharp gradient outliers. While spectral methods are accurate globally, WENO schemes are designed to handle such discontinuities robustly for first derivatives, particularly for advection terms.

*   **3.1 Implementation:** For each variable ($u, v, w, \rho'$) and each time slice, implement a 5th-order Weighted Essentially Non-Oscillatory (WENO) scheme to compute the first spatial derivatives along each Cartesian direction ($\partial/\partial x, \partial/\partial y, \partial/\partial z$).
    *   Ensure the scheme correctly applies periodic boundary conditions.
    *   Focus on the first derivatives as WENO is primarily for these. We will rely on spectral methods for second derivatives.
*   **3.2 Advection Term Construction:** Using the WENO-computed first derivatives, construct the advection term $(\mathbf{u} \cdot \nabla) \mathbf{u}$.

**Step 4: Temporal Derivative Computation**

With only 10 time slices, direct finite differencing will be noisy. We will use a more robust approach.

*   **4.1 Local Polynomial Regression:** For each spatial point $(x, y, z)$ and for each variable ($u, v, w, \rho'$), fit a **2nd-order polynomial** to all 10 time slices. A 2nd-order fit provides a good balance between capturing temporal trends and avoiding overfitting with sparse data. As a validation, **plot the polynomial fits against the raw data for a representative sample of spatial points** to visually confirm the quality of the fit and the smoothness of the extracted derivatives.
*   **4.2 Derivative Extraction:** Extract the temporal derivatives ($\partial u/\partial t, \partial v/\partial t, \partial w/\partial t, \partial \rho'/\partial t$) at each of the 10 original time points. This method will smooth out noise inherent in sparse temporal data.

**Step 5: Benchmarking Spatial Derivative Schemes for Incompressibility**

Before building the full feature library, we must select the most appropriate scheme for first spatial derivatives, especially considering the incompressibility constraint.

*   **5.1 Divergence Calculation:** For each time slice, compute the divergence of the velocity field, $\nabla \cdot \mathbf{u}$, using both the spectral method (from Step 2) and the WENO-based first derivatives (from Step 3).
*   **5.2 Error Quantification:**
    *   Calculate the L2 norm and the maximum absolute value of $\nabla \cdot \mathbf{u}$ across the entire domain for both schemes and all time slices.
    *   Crucially, identify the spatial gradient outlier locations (as determined in the EDA report) and quantify the L2 norm and maximum absolute value of $\nabla \cdot \mathbf{u}$ specifically within these regions for both schemes.
    *   **Visualize the divergence fields ($\nabla \cdot \mathbf{u}$) for both spectral and WENO schemes using spatial heatmaps or contour plots, particularly focusing on the identified sharp gradient regions. Also, generate histograms of the divergence values to compare their distributions.**
*   **5.3 Scheme Selection:** Compare the error metrics. The scheme that yields a significantly smaller divergence (closer to zero) across the domain, and particularly within the sharp gradient regions, will be selected for computing all first spatial derivatives for the final feature library. This ensures the incompressibility constraint is best satisfied by our generated features.

**Step 6: Feature Library Construction**

With our chosen spatial derivative scheme and computed temporal derivatives, we can now build the comprehensive library of candidate terms.

*   **6.1 Target Variables:** The target variables for equation discovery will be the temporal derivatives: $\partial u/\partial t$, $\partial v/\partial t$, $\partial w/\partial t$.
*   **6.2 Candidate Terms:** Generate a library of potential terms for the right-hand side of the momentum equations. This will include:
    *   **Linear Terms:** Viscous terms (e.g., $\nabla^2 u$, $\nabla^2 v$, $\nabla^2 w$).
    *   **Non-linear Terms:** Advection terms (e.g., $u \partial u/\partial x$, $v \partial u/\partial y$, $w \partial u/\partial z$, and all permutations for $v$ and $w$ components).
    *   **Cross-Terms:** Products of variables and their derivatives (e.g., $u \rho'$, $\rho' \partial u/\partial x$).
    *   **Pressure and Buoyancy Related Terms:** Since pressure is not a directly measured variable, and the EDA suggests near-incompressibility and potential Boussinesq effects, we will include various spatial gradients of scalar fields as potential candidates for pressure gradients or buoyancy forces. These include:
        *   Gradients of normalized density: $\partial \rho'/\partial x$, $\partial \rho'/\partial y$, $\partial \rho'/\partial z$. These can represent buoyancy forces or components of the pressure gradient.
        *   Gradients of kinetic energy: $\partial (u^2+v^2+w^2)/\partial x$, $\partial (u^2+v^2+w^2)/\partial y$, $\partial (u^2+v^2+w^2)/\partial z$.
        *   Gradients of density perturbation squared: $\partial (\rho'^2)/\partial x$, $\partial (\rho'^2)/\partial y$, $\partial (\rho'^2)/\partial z$.
        *   Gradients of divergence: $\partial (\nabla \cdot \mathbf{u})/\partial x$, $\partial (\nabla \cdot \mathbf{u})/\partial y$, $\partial (\nabla \cdot \mathbf{u})/\partial z$.
        *   If a specific direction for gravity is assumed (e.g., the z-axis, common in fluid systems), a direct buoyancy term like $g \rho'$ (where $g$ is a constant to be learned) should be included in the corresponding momentum equation (e.g., for $\partial w/\partial t$).
    *   **Constant Term:** Include a constant term to account for any potential mean offsets or unmodeled forces.
*   **6.3 Feature Matrix Assembly:** Organize these candidate terms into a feature matrix $\mathbf{\Theta}$, where each column is a candidate term evaluated at every spatial point and time slice.

**Step 7: Preliminary Equation Term Evaluation and Consistency Check**

Before full equation discovery, we will perform a preliminary check on the consistency of the generated features with the expected physics.

*   **7.1 Momentum Balance Check:** For each velocity component (e.g., $u$), evaluate the balance of the known physical terms: $\partial u/\partial t + (\mathbf{u} \cdot \nabla) u - \nu \nabla^2 u$. To obtain a more physically informed value for $\nu$, we will **preliminarily estimate the kinematic viscosity** by performing a **simple linear regression of $\partial u/\partial t$ against $\nabla^2 u$ (and similarly for $v, w$) across the entire domain and all time slices**. The average slope obtained from these regressions will serve as an initial estimate for $\nu$ for this consistency check. The calculated residual $R_u = \partial u/\partial t + (\mathbf{u} \cdot \nabla) u - \nu \nabla^2 u$ (and similarly $R_v, R_w$) represents the unmodeled terms, which, in the context of incompressible Navier-Stokes, would primarily correspond to the pressure gradient term (scaled by density).
*   **7.2 Residual Analysis:**
    *   Quantify the L2 norm and maximum absolute value of $R_u, R_v, R_w$ across the entire domain and specifically within the identified spatial gradient outlier locations.
    *   **Visualize the spatial distribution of the residuals ($R_u, R_v, R_w$) using heatmaps. Generate histograms of these residuals to understand their magnitude and distribution across the domain and within outlier regions. A significant non-zero residual would confirm the presence of a substantial pressure gradient, thereby reinforcing the need for appropriate pressure gradient proxy terms in the feature library.** This step serves as a final validation of the robustness of our derivative computations and a diagnostic for the importance of the unmeasured pressure term.

**Step 8: Final Feature Set Generation for Equation Discovery**

The final output of this project phase will be the data structures ready for a sparse regression algorithm.

*   **8.1 Target Vectors:** Create three separate target vectors: $\mathbf{\dot{u}} = \text{vec}(\partial u/\partial t)$, $\mathbf{\dot{v}} = \text{vec}(\partial v/\partial t)$, and $\mathbf{\dot{w}} = \text{vec}(\partial w/\partial t)$, where 'vec' denotes flattening the spatio-temporal data into a single vector.
*   **8.2 Feature Matrix:** Generate the final feature matrix $\mathbf{\Theta}$ (from Step 6.3), ensuring **all generated candidate terms** (e.g., $u \partial u/\partial x$, $\nabla^2 u$, $\nabla (u^2+v^2+w^2)$, etc.) are standardized **independently** (mean-subtracted and divided by their own standard deviations across all spatio-temporal points) to maintain numerical stability during sparse regression. This ensures that each derived feature contributes equally to the regression process, regardless of its magnitude or units. This matrix will be identical for all three momentum equations.
*   **8.3 Output Format:** The output will be the target vectors and the feature matrix, ready for input into a sparse regression algorithm (e.g., SINDy) to identify the coefficients of the governing equations.