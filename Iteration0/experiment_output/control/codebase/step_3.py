# filename: codebase/step_3.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
from datetime import datetime
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt

def load_standardized_field(path):
    arr = np.load(path, mmap_mode=None)
    if arr.ndim != 4:
        raise RuntimeError("Expected 4D array with shape (T, Nx, Ny, Nz). Got ndim=" + str(arr.ndim))
    return arr.astype(np.float32, copy=False)

def build_time_design_matrices(T):
    t = np.arange(T, dtype=np.float32)
    X = np.stack([t * t, t, np.ones_like(t)], axis=1).astype(np.float32)
    P = np.linalg.pinv(X).astype(np.float32)
    return t, X, P

def compute_temporal_derivative_quadratic(field, P, t):
    T, Nx, Ny, Nz = field.shape
    Npts = Nx * Ny * Nz
    Y = field.reshape(T, Npts).astype(np.float32, copy=False)
    beta = np.matmul(P, Y)
    a = beta[0, :]
    b = beta[1, :]
    dYdt = (2.0 * a[None, :] * t[:, None]) + b[None, :]
    dYdt = dYdt.reshape(T, Nx, Ny, Nz).astype(np.float32, copy=False)
    return dYdt

def gradient_energy_velocity_t0(data_dir):
    dux = np.load(os.path.join(data_dir, "deriv_spectral_u_dx.npy"), mmap_mode=None)[0]
    duy = np.load(os.path.join(data_dir, "deriv_spectral_u_dy.npy"), mmap_mode=None)[0]
    duz = np.load(os.path.join(data_dir, "deriv_spectral_u_dz.npy"), mmap_mode=None)[0]
    dvx = np.load(os.path.join(data_dir, "deriv_spectral_v_dx.npy"), mmap_mode=None)[0]
    dvy = np.load(os.path.join(data_dir, "deriv_spectral_v_dy.npy"), mmap_mode=None)[0]
    dvz = np.load(os.path.join(data_dir, "deriv_spectral_v_dz.npy"), mmap_mode=None)[0]
    dwx = np.load(os.path.join(data_dir, "deriv_spectral_w_dx.npy"), mmap_mode=None)[0]
    dwy = np.load(os.path.join(data_dir, "deriv_spectral_w_dy.npy"), mmap_mode=None)[0]
    dwz = np.load(os.path.join(data_dir, "deriv_spectral_w_dz.npy"), mmap_mode=None)[0]
    G2 = (dux * dux + duy * duy + duz * duz + dvx * dvx + dvy * dvy + dvz * dvz + dwx * dwx + dwy * dwy + dwz * dwz).astype(np.float32)
    shape_tuple = dux.shape
    return G2, shape_tuple

def select_validation_points(G2):
    flat = G2.ravel()
    q_low = np.percentile(flat, 10.0)
    q_high = np.percentile(flat, 99.9)
    low_mask = flat <= q_low
    high_mask = flat >= q_high
    if not np.any(low_mask):
        low_idx = int(np.argmin(flat))
    else:
        cand = np.where(low_mask)[0]
        low_vals = flat[cand]
        low_idx = int(cand[int(np.argmin(low_vals))])
    if not np.any(high_mask):
        high_idx = int(np.argmax(flat))
    else:
        candh = np.where(high_mask)[0]
        high_vals = flat[candh]
        high_idx = int(candh[int(np.argmax(high_vals))])
    NxNyNz = G2.shape
    ix_s, iy_s, iz_s = np.unravel_index(low_idx, NxNyNz)
    ix_h, iy_h, iz_h = np.unravel_index(high_idx, NxNyNz)
    return (ix_s, iy_s, iz_s), (ix_h, iy_h, iz_h)

def extract_time_series(field, coord):
    ix, iy, iz = coord
    return field[:, ix, iy, iz].astype(np.float32, copy=False)

def quadratic_fit_series(t, y):
    coeffs = np.polyfit(t.astype(np.float64), y.astype(np.float64), deg=2)
    t_dense = np.linspace(float(np.min(t)), float(np.max(t)), 200).astype(np.float32)
    y_fit_dense = np.polyval(coeffs, t_dense.astype(np.float64)).astype(np.float32)
    y_fit_on_grid = np.polyval(coeffs, t.astype(np.float64)).astype(np.float32)
    rmse = float(np.sqrt(np.mean((y_fit_on_grid - y.astype(np.float32)) ** 2)))
    return coeffs.astype(np.float64), t_dense, y_fit_dense, y_fit_on_grid, rmse

def plot_validation_curves(t, series_dict, fit_dict, title, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    keys = ["u", "v", "w", "rho_prime"]
    titles = ["u(t) at selected point", "v(t) at selected point", "w(t) at selected point", "rho_prime(t) at selected point"]
    for idx, key in enumerate(keys):
        ax = axes[idx // 2, idx % 2]
        ax.plot(t, series_dict[key], "o", label="raw", markersize=4)
        t_dense, y_fit_dense = fit_dict[key]
        ax.plot(t_dense, y_fit_dense, "-", label="quadratic fit", linewidth=1.8)
        ax.set_title(titles[idx])
        ax.set_xlabel("time index [a.u.]")
        ax.set_ylabel("standardized value [unitless]")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", frameon=False)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

def stats_summary(name, arr):
    m = float(np.mean(arr))
    s = float(np.std(arr))
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    return name + " - mean: " + str(m) + ", std: " + str(s) + ", min: " + str(mn) + ", max: " + str(mx)

if __name__ == '__main__':
    data_dir = "data"
    stats_path = os.path.join(data_dir, "standardization_stats.npz")
    st = np.load(stats_path)
    T = int(st["T"])
    Nx = int(st["Nx"])
    Ny = int(st["Ny"])
    Nz = int(st["Nz"])
    t, X, P = build_time_design_matrices(T)
    G2, shape_tuple = gradient_energy_velocity_t0(data_dir)
    if shape_tuple != (Nx, Ny, Nz):
        raise RuntimeError("Shape mismatch between derivatives and standardized fields.")
    smooth_coord, sharp_coord = select_validation_points(G2)
    smooth_val = float(G2[smooth_coord[0], smooth_coord[1], smooth_coord[2]])
    sharp_val = float(G2[sharp_coord[0], sharp_coord[1], sharp_coord[2]])
    print("Selected smooth coordinate (ix, iy, iz): " + str(smooth_coord) + " with gradient energy G2: " + str(smooth_val))
    print("Selected sharp coordinate (ix, iy, iz): " + str(sharp_coord) + " with gradient energy G2: " + str(sharp_val))
    paths = {
        "u": os.path.join(data_dir, "standardized_u.npy"),
        "v": os.path.join(data_dir, "standardized_v.npy"),
        "w": os.path.join(data_dir, "standardized_w.npy"),
        "rho_prime": os.path.join(data_dir, "standardized_rho_prime.npy")
    }
    save_paths = {
        "u": os.path.join(data_dir, "temporal_derivative_u.npy"),
        "v": os.path.join(data_dir, "temporal_derivative_v.npy"),
        "w": os.path.join(data_dir, "temporal_derivative_w.npy"),
        "rho_prime": os.path.join(data_dir, "temporal_derivative_rho_prime.npy")
    }
    series_smooth = {}
    series_sharp = {}
    fit_smooth = {}
    fit_sharp = {}
    rmse_summaries = []
    for key in ["u", "v", "w", "rho_prime"]:
        fld = load_standardized_field(paths[key])
        ddt = compute_temporal_derivative_quadratic(fld, P, t)
        np.save(save_paths[key], ddt.astype(np.float32, copy=False))
        print("Saved temporal derivatives for " + key + " to " + save_paths[key])
        print(stats_summary("d" + key + "/dt (quadratic fit)", ddt))
        ys = extract_time_series(fld, smooth_coord)
        yh = extract_time_series(fld, sharp_coord)
        coeff_s, t_dense_s, yfit_dense_s, yfit_grid_s, rmse_s = quadratic_fit_series(t, ys)
        coeff_h, t_dense_h, yfit_dense_h, yfit_grid_h, rmse_h = quadratic_fit_series(t, yh)
        series_smooth[key] = ys
        series_sharp[key] = yh
        fit_smooth[key] = (t_dense_s, yfit_dense_s)
        fit_sharp[key] = (t_dense_h, yfit_dense_h)
        rmse_summaries.append("RMSE quadratic fit at smooth point for " + key + ": " + str(rmse_s))
        rmse_summaries.append("RMSE quadratic fit at sharp point for " + key + ": " + str(rmse_h))
        del fld, ddt
    for line in rmse_summaries:
        print(line)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    smooth_title = "Quadratic temporal fit at smooth point " + str(smooth_coord)
    sharp_title = "Quadratic temporal fit at sharp-gradient point " + str(sharp_coord)
    path_smooth_plot = os.path.join(data_dir, "temporal_fit_smooth_1_" + ts + ".png")
    path_sharp_plot = os.path.join(data_dir, "temporal_fit_sharp_2_" + ts + ".png")
    plot_validation_curves(t, series_smooth, fit_smooth, smooth_title, path_smooth_plot)
    plot_validation_curves(t, series_sharp, fit_sharp, sharp_title, path_sharp_plot)
    print(path_smooth_plot)
    print(path_sharp_plot)