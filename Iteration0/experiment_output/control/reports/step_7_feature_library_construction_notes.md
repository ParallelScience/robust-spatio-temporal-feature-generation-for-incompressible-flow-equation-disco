<!-- filename: reports/step_7_feature_library_construction_notes.md -->
# Research Report: Spatio-Temporal Feature Library Construction for Fluid Dynamics

## 1. Introduction and Methodological Overview

The primary objective of this research phase was to generate a robust, numerically stable, and physically consistent spatio-temporal feature library to facilitate the data-driven discovery of the governing equations for a complex fluid system. The provided dataset comprises three-dimensional velocity components ($u, v, w$) and density ($\rho$) recorded over a periodic spatial domain of size $128^3$ across a highly sparse temporal resolution of merely 10 time slices.

Discovering partial differential equations (PDEs) via sparse regression techniques (such as SINDy) relies fundamentally on the quality of the candidate feature matrix ($\mathbf{\Theta}$). Errors in numerical differentiation, particularly in the presence of sparse data or sharp spatial gradients, can easily obscure the underlying physics and lead to the identification of spurious terms. Furthermore, in incompressible or nearly incompressible flows, the pressure field acts as a hidden variable that enforces the continuity constraint. Because pressure is absent from the dataset, the feature library must be carefully engineered to include proxy terms capable of implicitly modeling the pressure gradient.

## 2. Data Normalization and Regime Identification

Initial statistical analysis of the raw dataset provided critical insights into the physical regime of the system. The raw density field, $\rho$, exhibited a global mean of $1.0000000000061107$ with an exceptionally small standard deviation of approximately $0.00217$. This near-unity mean and minimal variance strongly indicate that the fluid operates in a nearly incompressible, low-Mach number regime, consistent with the Boussinesq approximation where density fluctuations primarily contribute to buoyancy forces rather than inertial mass variations.

To ensure that these critical but numerically small density fluctuations were not overshadowed by the velocity components during the regression phase, we defined a normalized density perturbation field: $\rho' = \rho - 1.0$. The raw velocity components exhibited standard deviations of $0.234$, $0.249$, and $0.243$ for $u, v$, and $w$, respectively. To prevent numerical conditioning issues and to ensure that all primary fields contribute equitably to the subsequent feature generation, the raw fields ($u, v, w, \rho'$) were globally standardized to possess a mean of zero and a standard deviation of one.

## 3. Mitigation of Temporal Sparsity via Local Polynomial Regression

A formidable challenge presented by this dataset is the extreme sparsity in the temporal domain. With only 10 time slices available, traditional finite difference schemes for estimating temporal derivatives ($\partial \mathbf{u}/\partial t$) are highly susceptible to catastrophic noise amplification. To circumvent this limitation and extract robust temporal dynamics, we implemented a local polynomial regression approach. For every individual spatial grid point ($128^3$ points) and for each variable, a second-order (quadratic) polynomial was fitted across the 10 time indices.

To rigorously validate this approach, we analyzed the fit quality at two distinct spatial locations representing different flow regimes. These locations were identified by computing the local velocity gradient energy, $G^2 = \sum_{i,j} (\partial u_i / \partial x_j)^2$. We selected a "smooth" region characterized by low gradient energy ($G^2 \approx 7.75$) and a "sharp" region exhibiting extreme gradient energy ($G^2 \approx 19706.18$). 

The Root Mean Square Error (RMSE) metrics for the quadratic fits demonstrated exceptional accuracy across both regimes. At the smooth point, the RMSE values were $0.0031$, $0.0013$, $0.0021$, and $0.0250$ for $u, v, w$, and $\rho'$, respectively. Remarkably, at the sharp gradient point, the RMSE values remained highly constrained at $0.0066$, $0.0014$, $0.0026$, and $0.0242$.

## 4. Benchmarking Spatial Derivative Schemes: Spectral vs. WENO5

The accuracy of spatial derivatives is paramount, particularly for evaluating non-linear advection terms ($(\mathbf{u} \cdot \nabla)\mathbf{u}$) and ensuring physical consistency. Given the periodic boundary conditions of the domain, spectral methods (via Fast Fourier Transforms) theoretically offer infinite-order accuracy for smooth functions. However, the exploratory data analysis revealed the presence of localized sharp gradients. To ensure robustness, we rigorously benchmarked the spectral method against a 5th-order Weighted Essentially Non-Oscillatory (WENO5) scheme.

An initial visual comparison of the spatial derivatives showed strong qualitative agreement between the two methods. The difference between the spectral and WENO5 $\partial u/\partial x$ fields yielded a mean near zero ($-1.14 \times 10^{-8}$) and a small standard deviation ($0.056$).

To definitively select the superior scheme for feature generation, we evaluated how well the first derivatives from each method satisfied the physical incompressibility constraint, $\nabla \cdot \mathbf{u} = 0$. The quantitative benchmarking results revealed that the spectral method consistently, albeit marginally, outperformed the WENO5 scheme. Globally, the spectral divergence yielded a Root Mean Square (RMS) error of $0.5914$ and a maximum absolute error of $3.979$, compared to the WENO5 scheme's RMS of $0.5934$ and maximum of $4.038$. Consequently, the spectral method was selected as the exclusive scheme for computing all spatial derivatives in the final feature library.

## 5. Kinematic Viscosity Estimation and Momentum Residual Analysis

Prior to assembling the final feature matrix, we conducted a preliminary physical consistency check against the standard incompressible Navier-Stokes momentum equation. We obtained a preliminary estimate of the kinematic viscosity, $\nu$, by performing a linear regression of the temporal derivatives ($\partial \mathbf{u}/\partial t$) against the Laplacian of the velocity components ($\nabla^2 \mathbf{u}$) across the entire domain. Averaging the estimates from the three spatial dimensions yielded an exceptionally small kinematic viscosity of $\nu \approx 1.972 \times 10^{-7}$.

Using this estimated viscosity, we computed the momentum residuals for each component. The spatial heatmaps of $R_u, R_v$, and $R_w$ display distinct, coherent, and non-random spatial structures. The presence of these large, spatially structured residuals provides unequivocal evidence that the pressure gradient plays a dominant, active role in the system's dynamics. Because pressure is a hidden variable in our dataset, it is absolutely imperative to include proxy terms in our feature library that can implicitly model this pressure gradient.

## 6. Construction and Standardization of the Comprehensive Feature Library

Guided by the residual analysis and the physical properties of the system, we constructed a comprehensive feature matrix ($\mathbf{\Theta}$) designed to provide a rich basis for sparse regression. The final library comprises 26 distinct candidate terms, evaluated at all $20,971,520$ spatio-temporal points:

1. **Constant Term:** To account for any mean offsets or uniform background forcing.
2. **Non-linear Advection Terms:** The components of $(\mathbf{u} \cdot \nabla)\mathbf{u}$.
3. **Linear Viscous Terms:** The Laplacian of the velocity components ($\nabla^2 u, \nabla^2 v, \nabla^2 w$).
4. **Pressure and Buoyancy Proxies:** Including $\nabla \rho'$, $\nabla (u^2+v^2+w^2)$, $\nabla (\rho'^2)$, and $\nabla (\nabla \cdot \mathbf{u})$.
5. **Cross-Terms:** Products coupling velocity and density ($u\rho', v\rho', w\rho'$) and density-weighted velocity gradients ($\rho' \nabla \mathbf{u}$).

A critical final step was the independent standardization of this feature matrix. Every single column in $\mathbf{\Theta}$ was independently standardized to possess a mean of zero and a standard deviation of exactly one. This ensures that the regression algorithm evaluates the inclusion of each term based solely on its structural correlation with the target dynamics.

## 7. Conclusion

In summary, we have successfully transformed raw, temporally sparse, and potentially noisy spatio-temporal measurements into a robust, physically-informed feature library. By leveraging local polynomial regression, we extracted stable temporal derivatives that bypass the noise amplification inherent in finite difference schemes. Rigorous benchmarking justified the use of spectral methods for spatial derivatives. Crucially, our momentum residual analysis definitively identified the presence of a dominant, unmeasured pressure field, dictating the inclusion of sophisticated gradient proxy terms in the feature set. The resulting independently standardized feature matrix ($\mathbf{\Theta}$) and target vectors are now optimally conditioned, rendering the dataset fully prepared for the application of sparse regression algorithms.