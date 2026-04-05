# filename: codebase/step_2.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
from datetime import datetime
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt

def build_wavenumbers(N, L):
    dx = L / float(N)
    f = np.fft.fftfreq(N, d=dx)
    k = 2.0 * np.pi * f
    nyq = 1.0 / (2.0 * dx)
    mask_nyq = np.isclose(np.abs(f), nyq)
    k = k.astype(np.float32)
    k[mask_nyq] = 0.0
    return k

def spectral_derivatives_slice(phi, kx, ky, kz):
    F = np.fft.fftn(phi)
    kx3 = kx[:, None, None]
    ky3 = ky[None, :, None]
    kz3 = kz[None, None, :]
    dphidx = np.fft.ifftn(1j * kx3 * F).real.astype(np.float32)
    dphidy = np.fft.ifftn(1j * ky3 * F).real.astype(np.float32)
    dphidz = np.fft.ifftn(1j * kz3 * F).real.astype(np.float32)
    k2 = (kx3 * kx3) + (ky3 * ky3) + (kz3 * kz3)
    lap_phi = np.fft.ifftn(-k2 * F).real.astype(np.float32)
    return dphidx, dphidy, dphidz, lap_phi

def spectral_second_derivative_x_slice(phi, kx):
    F = np.fft.fftn(phi)
    kx3 = kx[:, None, None]
    d2x = np.fft.ifftn(-(kx3 * kx3) * F).real.astype(np.float32)
    return d2x

def weno5_first_derivative(u, dx, axis, eps=1e-6, a_split=1.0):
    f = u.astype(np.float32)
    a = float(a_split)
    f_plus = 0.5 * (f + a * u)
    f_minus = 0.5 * (f - a * u)
    im2 = np.roll(f_plus, 2, axis=axis)
    im1 = np.roll(f_plus, 1, axis=axis)
    i0 = f_plus
    ip1 = np.roll(f_plus, -1, axis=axis)
    ip2 = np.roll(f_plus, -2, axis=axis)
    beta0 = (13.0 / 12.0) * (im2 - 2.0 * im1 + i0) * (im2 - 2.0 * im1 + i0) + 0.25 * (im2 - 4.0 * im1 + 3.0 * i0) * (im2 - 4.0 * im1 + 3.0 * i0)
    beta1 = (13.0 / 12.0) * (im1 - 2.0 * i0 + ip1) * (im1 - 2.0 * i0 + ip1) + 0.25 * (im1 - ip1) * (im1 - ip1)
    beta2 = (13.0 / 12.0) * (i0 - 2.0 * ip1 + ip2) * (i0 - 2.0 * ip1 + ip2) + 0.25 * (3.0 * i0 - 4.0 * ip1 + ip2) * (3.0 * i0 - 4.0 * ip1 + ip2)
    d0 = 0.1
    d1 = 0.6
    d2 = 0.3
    alpha0 = d0 / ((eps + beta0) * (eps + beta0))
    alpha1 = d1 / ((eps + beta1) * (eps + beta1))
    alpha2 = d2 / ((eps + beta2) * (eps + beta2))
    alphasum = alpha0 + alpha1 + alpha2
    w0 = alpha0 / alphasum
    w1 = alpha1 / alphasum
    w2 = alpha2 / alphasum
    p0 = (2.0 * im2 - 7.0 * im1 + 11.0 * i0) / 6.0
    p1 = (-1.0 * im1 + 5.0 * i0 + 2.0 * ip1) / 6.0
    p2 = (2.0 * i0 + 5.0 * ip1 - 1.0 * ip2) / 6.0
    h_plus = w0 * p0 + w1 * p1 + w2 * p2
    ip3m = np.roll(f_minus, -3, axis=axis)
    ip2m = np.roll(f_minus, -2, axis=axis)
    ip1m = np.roll(f_minus, -1, axis=axis)
    i0m = f_minus
    im1m = np.roll(f_minus, 1, axis=axis)
    beta0m = (13.0 / 12.0) * (ip3m - 2.0 * ip2m + ip1m) * (ip3m - 2.0 * ip2m + ip1m) + 0.25 * (ip3m - 4.0 * ip2m + 3.0 * ip1m) * (ip3m - 4.0 * ip2m + 3.0 * ip1m)
    beta1m = (13.0 / 12.0) * (ip2m - 2.0 * ip1m + i0m) * (ip2m - 2.0 * ip1m + i0m) + 0.25 * (ip2m - i0m) * (ip2m - i0m)
    beta2m = (13.0 / 12.0) * (ip1m - 2.0 * i0m + im1m) * (ip1m - 2.0 * i0m + im1m) + 0.25 * (3.0 * ip1m - 4.0 * i0m + im1m) * (3.0 * ip1m - 4.0 * i0m + im1m)
    alpha0m = d0 / ((eps + beta0m) * (eps + beta0m))
    alpha1m = d1 / ((eps + beta1m) * (eps + beta1m))
    alpha2m = d2 / ((eps + beta2m) * (eps + beta2m))
    alphasumm = alpha0m + alpha1m + alpha2m
    w0m = alpha0m / alphasumm
    w1m = alpha1m / alphasumm
    w2m = alpha2m / alphasumm
    q0 = (-1.0 * ip3m + 5.0 * ip2m + 2.0 * ip1m) / 6.0
    q1 = (2.0 * ip2m + 5.0 * ip1m - 1.0 * i0m) / 6.0
    q2 = (11.0 * ip1m - 7.0 * i0m + 2.0 * im1m) / 6.0
    h_minus = w0m * q0 + w1m * q1 + w2m * q2
    h = h_plus + h_minus
    flux_diff = h - np.roll(h, 1, axis=axis)
    dudx = flux_diff / dx
    return dudx.astype(np.float32)

def save_array(path, arr):
    np.save(path, arr)

def stats_summary(name, arr):
    m = float(np.mean(arr))
    s = float(np.std(arr))
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    return name + " - mean: " + str(m) + ", std: " + str(s) + ", min: " + str(mn) + ", max: " + str(mx)

if __name__ == '__main__':
    data_dir = "data"
    path_u = os.path.join(data_dir, "standardized_u.npy")
    path_v = os.path.join(data_dir, "standardized_v.npy")
    path_w = os.path.join(data_dir, "standardized_w.npy")
    path_rhop = os.path.join(data_dir, "standardized_rho_prime.npy")
    try:
        u = np.load(path_u, mmap_mode=None)
        v = np.load(path_v, mmap_mode=None)
        w = np.load(path_w, mmap_mode=None)
        rhop = np.load(path_rhop, mmap_mode=None)
    except Exception as e:
        print("Failed to load standardized fields from data/. Error: " + str(e))
        raise
    if u.ndim != 4:
        print("Unexpected array dimensionality. Expected 4D arrays with shape (T, Nx, Ny, Nz).")
        raise RuntimeError("Invalid input array shape.")
    T, Nx, Ny, Nz = u.shape
    Lx = 1.0
    Ly = 1.0
    Lz = 1.0
    dx = Lx / float(Nx)
    dy = Ly / float(Ny)
    dz = Lz / float(Nz)
    kx = build_wavenumbers(Nx, Lx)
    ky = build_wavenumbers(Ny, Ly)
    kz = build_wavenumbers(Nz, Lz)
    variables = {
        "u": u.astype(np.float32, copy=False),
        "v": v.astype(np.float32, copy=False),
        "w": w.astype(np.float32, copy=False),
        "rho_prime": rhop.astype(np.float32, copy=False)
    }
    for var_name, var_data in variables.items():
        deriv_dx = np.empty((T, Nx, Ny, Nz), dtype=np.float32)
        deriv_dy = np.empty((T, Nx, Ny, Nz), dtype=np.float32)
        deriv_dz = np.empty((T, Nx, Ny, Nz), dtype=np.float32)
        lap_arr = np.empty((T, Nx, Ny, Nz), dtype=np.float32)
        for t in range(T):
            dpx, dpy, dpz, lapphi = spectral_derivatives_slice(var_data[t], kx, ky, kz)
            deriv_dx[t] = dpx
            deriv_dy[t] = dpy
            deriv_dz[t] = dpz
            lap_arr[t] = lapphi
        save_array(os.path.join(data_dir, "deriv_spectral_" + var_name + "_dx.npy"), deriv_dx)
        save_array(os.path.join(data_dir, "deriv_spectral_" + var_name + "_dy.npy"), deriv_dy)
        save_array(os.path.join(data_dir, "deriv_spectral_" + var_name + "_dz.npy"), deriv_dz)
        save_array(os.path.join(data_dir, "laplacian_spectral_" + var_name + ".npy"), lap_arr)
        del deriv_dx, deriv_dy, deriv_dz, lap_arr
        w_dx = np.empty((T, Nx, Ny, Nz), dtype=np.float32)
        w_dy = np.empty((T, Nx, Ny, Nz), dtype=np.float32)
        w_dz = np.empty((T, Nx, Ny, Nz), dtype=np.float32)
        for t in range(T):
            w_dx[t] = weno5_first_derivative(var_data[t], dx, axis=0, eps=1e-6, a_split=1.0)
            w_dy[t] = weno5_first_derivative(var_data[t], dy, axis=1, eps=1e-6, a_split=1.0)
            w_dz[t] = weno5_first_derivative(var_data[t], dz, axis=2, eps=1e-6, a_split=1.0)
        save_array(os.path.join(data_dir, "deriv_weno_" + var_name + "_dx.npy"), w_dx)
        save_array(os.path.join(data_dir, "deriv_weno_" + var_name + "_dy.npy"), w_dy)
        save_array(os.path.join(data_dir, "deriv_weno_" + var_name + "_dz.npy"), w_dz)
        del w_dx, w_dy, w_dz
    t_plot = 0
    z_idx = Nz // 2
    u_t = variables["u"][t_plot]
    du_spec_x, _, _, _ = spectral_derivatives_slice(u_t, kx, ky, kz)
    du_weno_x = weno5_first_derivative(u_t, dx, axis=0, eps=1e-6, a_split=1.0)
    d2u_dx2_spec = spectral_second_derivative_x_slice(u_t, kx)
    slice_spec = du_spec_x[:, :, z_idx]
    slice_weno = du_weno_x[:, :, z_idx]
    slice_d2x = d2u_dx2_spec[:, :, z_idx]
    vmax = float(np.max(np.abs(np.concatenate([slice_spec.ravel(), slice_weno.ravel()]))))
    if vmax <= 0.0 or not np.isfinite(vmax):
        vmax = 1.0
    print(stats_summary("du/dx (spectral) slice", slice_spec))
    print(stats_summary("du/dx (WENO5) slice", slice_weno))
    diff = slice_spec - slice_weno
    print(stats_summary("difference (spectral - WENO5) slice", diff))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    im0 = axes[0].imshow(slice_spec.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[0].set_title("du/dx Spectral (t=0, z mid)")
    axes[0].set_xlabel("x [a.u.]")
    axes[0].set_ylabel("y [a.u.]")
    axes[0].grid(True, linestyle="--", alpha=0.3)
    cbar0 = plt.colorbar(im0, ax=axes[0])
    cbar0.set_label("du/dx [a.u.^-1]")
    im1 = axes[1].imshow(slice_weno.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[1].set_title("du/dx WENO5 (t=0, z mid)")
    axes[1].set_xlabel("x [a.u.]")
    axes[1].set_ylabel("y [a.u.]")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    cbar1 = plt.colorbar(im1, ax=axes[1])
    cbar1.set_label("du/dx [a.u.^-1]")
    im2 = axes[2].imshow(slice_d2x.T, origin="lower", extent=[0.0, 1.0, 0.0, 1.0], cmap="coolwarm", aspect="auto")
    axes[2].set_title("d2u/dx2 Spectral (t=0, z mid)")
    axes[2].set_xlabel("x [a.u.]")
    axes[2].set_ylabel("y [a.u.]")
    axes[2].grid(True, linestyle="--", alpha=0.3)
    cbar2 = plt.colorbar(im2, ax=axes[2])
    cbar2.set_label("d2u/dx2 [a.u.^-2]")
    plt.tight_layout()
    plot_path = os.path.join(data_dir, "derivative_comparison_1_" + ts + ".png")
    plt.savefig(plot_path, dpi=300)
    print(plot_path)