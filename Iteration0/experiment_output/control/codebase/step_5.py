# filename: codebase/step_5.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
from datetime import datetime
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from step_2 import build_wavenumbers, spectral_derivatives_slice

def load_memmap(path):
    return np.load(path, mmap_mode='r')

def open_out_memmap(path, shape, dtype=np.float32):
    return np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)

def compute_divergence_t(du_dx, dv_dy, dw_dz, t):
    return (du_dx[t] + dv_dy[t] + dw_dz[t]).astype(np.float32, copy=False)

def aggregate_divergence_rms_and_max(du_dx_spec, dv_dy_spec, dw_dz_spec, du_dx_weno, dv_dy_weno, dw_dz_weno):
    T = du_dx_spec.shape[0]
    sumsq_spec = 0.0
    sumsq_weno = 0.0
    maxabs_spec = 0.0
    maxabs_weno = 0.0
    total_count = float(du_dx_spec.size)
    for t in range(T):
        div_spec = compute_divergence_t(du_dx_spec, dv_dy_spec, dw_dz_spec, t)
        div_weno = compute_divergence_t(du_dx_weno, dv_dy_weno, dw_dz_weno, t)
        sumsq_spec += float(np.sum(div_spec * div_spec))
        sumsq_weno += float(np.sum(div_weno * div_weno))
        ms = float(np.max(np.abs(div_spec)))
        mw = float(np.max(np.abs(div_weno)))
        if ms > maxabs_spec: maxabs_spec = ms
        if mw > maxabs_weno: maxabs_weno = mw
    rms_spec = float(np.sqrt(sumsq_spec / total_count))
    rms_weno = float(np.sqrt(sumsq_weno / total_count))
    return {'rms_spec': rms_spec, 'rms_weno': rms_weno, 'max_spec': maxabs_spec, 'max_weno': maxabs_weno, 'T': int(T)}

def estimate_nu_zero_intercept(ddt_mem, lap_mem):
    num = 0.0
    den = 0.0
    T = ddt_mem.shape[0]
    for t in range(T):
        x = lap_mem[t].astype(np.float32, copy=False)
        y = ddt_mem[t].astype(np.float32, copy=False)
        num += float(np.sum(x * y))
        den += float(np.sum(x * x))
    return float(num / den) if den != 0.0 else 0.0

def compute_velocity_gradient_energy_t(grad_spec_dict, t):
    u_dx = grad_spec_dict['u_dx'][t]
    u_dy = grad_spec_dict['u_dy'][t]
    u_dz = grad_spec_dict['u_dz'][t]
    v_dx = grad_spec_dict['v_dx'][t]
    v_dy = grad_spec_dict['v_dy'][t]
    v_dz = grad_spec_dict['v_dz'][t]
    w_dx = grad_spec_dict['w_dx'][t]
    w_dy = grad_spec_dict['w_dy'][t]
    w_dz = grad_spec_dict['w_dz'][t]
    return (u_dx*u_dx + u_dy*u_dy + u_dz*u_dz + v_dx*v_dx + v_dy*v_dy + v_dz*v_dz + w_dx*w_dx + w_dy*w_dy + w_dz*w_dz).astype(np.float32, copy=False)

def compute_advection_components_t(u_t, v_t, w_t, du_dx_t, du_dy_t, du_dz_t, dv_dx_t, dv_dy_t, dv_dz_t, dw_dx_t, dw_dy_t, dw_dz_t):
    adv_u_t = (u_t * du_dx_t + v_t * du_dy_t + w_t * du_dz_t).astype(np.float32, copy=False)
    adv_v_t = (u_t * dv_dx_t + v_t * dv_dy_t + w_t * dv_dz_t).astype(np.float32, copy=False)
    adv_w_t = (u_t * dw_dx_t + v_t * dw_dy_t + w_t * dw_dz_t).astype(np.float32, copy=False)
    return adv_u_t, adv_v_t, adv_w_t

def compute_grad_ke_components_t(u_t, v_t, w_t, du_dx_t, dv_dx_t, dw_dx_t, du_dy_t, dv_dy_t, dw_dy_t, du_dz_t, dv_dz_t, dw_dz_t):
    dke_dx = (u_t * du_dx_t + v_t * dv_dx_t + w_t * dw_dx_t).astype(np.float32, copy=False)
    dke_dy = (u_t * du_dy_t + v_t * dv_dy_t + w_t * dw_dy_t).astype(np.float32, copy=False)
    dke_dz = (u_t * du_dz_t + v_t * dv_dz_t + w_t * dw_dz_t).astype(np.float32, copy=False)
    return dke_dx, dke_dy, dke_dz

def compute_grad_divergence_spectral(data_dir, div_mem, Lx, Ly, Lz, save_prefix):
    T, Nx, Ny, Nz = div_mem.shape
    kx = build_wavenumbers(Nx, Lx)
    ky = build_wavenumbers(Ny, Ly)
    kz = build_wavenumbers(Nz, Lz)
    path_gx = os.path.join(data_dir, save_prefix + '_dx.npy')
    path_gy = os.path.join(data_dir, save_prefix + '_dy.npy')
    path_gz = os.path.join(data_dir, save_prefix + '_dz.npy')
    gx = open_out_memmap(path_gx, (T, Nx, Ny, Nz), dtype=np.float32)
    gy = open_out_memmap(path_gy, (T, Nx, Ny, Nz), dtype=np.float32)
    gz = open_out_memmap(path_gz, (T, Nx, Ny, Nz), dtype=np.float32)
    for t in range(T):
        dphidx, dphidy, dphidz, _ = spectral_derivatives_slice(div_mem[t], kx, ky, kz)
        gx[t] = dphidx
        gy[t] = dphidy
        gz[t] = dphidz
    del gx, gy, gz
    return {'grad_div_dx': path_gx, 'grad_div_dy': path_gy, 'grad_div_dz': path_gz}

def save_constant_feature(data_dir, shape, name):
    path = os.path.join(data_dir, name + '.npy')
    mm = open_out_memmap(path, shape, dtype=np.float32)
    mm[:] = 1.0
    del mm
    return path

def l2_and_max_over_mask(arr, mask=None):
    flat = arr[mask].ravel() if mask is not None else arr.ravel()
    if flat.size == 0: return 0.0, 0.0, 0
    return float(np.sqrt(np.sum(flat * flat))), float(np.max(np.abs(flat))), int(flat.size)

def summarize_feature(path, name):
    arr = load_memmap(path)
    return name + ' - mean: ' + str(np.mean(arr)) + ', std: ' + str(np.std(arr)) + ', min: ' + str(np.min(arr)) + ', max: ' + str(np.max(arr))

def plot_residuals(res_u_slice, res_v_slice, res_w_slice, hist_u_counts, hist_v_counts, hist_w_counts, bins_u, bins_v, bins_w, save_path):
    vmax = max(np.percentile(np.abs(res_u_slice).ravel(), 99.0), np.percentile(np.abs(res_v_slice).ravel(), 99.0), np.percentile(np.abs(res_w_slice).ravel(), 99.0))
    if vmax <= 0.0: vmax = 1.0
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    for i, (res, title, counts, bins) in enumerate(zip([res_u_slice, res_v_slice, res_w_slice], ['R_u', 'R_v', 'R_w'], [hist_u_counts, hist_v_counts, hist_w_counts], [bins_u, bins_v, bins_w])):
        im = axes[i, 0].imshow(res.T, origin='lower', extent=[0.0, 1.0, 0.0, 1.0], cmap='coolwarm', vmin=-vmax, vmax=vmax, aspect='auto')
        axes[i, 0].set_title(title + ' (t=0, z mid)')
        plt.colorbar(im, ax=axes[i, 0])
        centers = 0.5 * (bins[:-1] + bins[1:])
        axes[i, 1].plot(centers, counts, '-', linewidth=1.6)
        axes[i, 1].set_yscale('log')
        axes[i, 1].set_title(title + ' distribution')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

if __name__ == '__main__':
    data_dir = 'data'
    st = np.load(os.path.join(data_dir, 'standardization_stats.npz'))
    T, Nx, Ny, Nz = int(st['T']), int(st['Nx']), int(st['Ny']), int(st['Nz'])
    u_mem, v_mem, w_mem, rhop_mem = load_memmap(os.path.join(data_dir, 'standardized_u.npy')), load_memmap(os.path.join(data_dir, 'standardized_v.npy')), load_memmap(os.path.join(data_dir, 'standardized_w.npy')), load_memmap(os.path.join(data_dir, 'standardized_rho_prime.npy'))
    du_dx_spec, du_dy_spec, du_dz_spec = load_memmap(os.path.join(data_dir, 'deriv_spectral_u_dx.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_u_dy.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_u_dz.npy'))
    dv_dx_spec, dv_dy_spec, dv_dz_spec = load_memmap(os.path.join(data_dir, 'deriv_spectral_v_dx.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_v_dy.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_v_dz.npy'))
    dw_dx_spec, dw_dy_spec, dw_dz_spec = load_memmap(os.path.join(data_dir, 'deriv_spectral_w_dx.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_w_dy.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_w_dz.npy'))
    drhop_dx_spec, drhop_dy_spec, drhop_dz_spec = load_memmap(os.path.join(data_dir, 'deriv_spectral_rho_prime_dx.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_rho_prime_dy.npy')), load_memmap(os.path.join(data_dir, 'deriv_spectral_rho_prime_dz.npy'))
    du_dx_weno, dv_dy_weno, dw_dz_weno = load_memmap(os.path.join(data_dir, 'deriv_weno_u_dx.npy')), load_memmap(os.path.join(data_dir, 'deriv_weno_v_dy.npy')), load_memmap(os.path.join(data_dir, 'deriv_weno_w_dz.npy'))
    div_bench = aggregate_divergence_rms_and_max(du_dx_spec, dv_dy_spec, dw_dz_spec, du_dx_weno, dv_dy_weno, dw_dz_weno)
    scheme = 'spectral' if div_bench['rms_spec'] <= div_bench['rms_weno'] else 'weno'
    if scheme == 'spectral':
        du_dx, du_dy, du_dz, dv_dx, dv_dy, dv_dz, dw_dx, dw_dy, dw_dz = du_dx_spec, du_dy_spec, du_dz_spec, dv_dx_spec, dv_dy_spec, dv_dz_spec, dw_dx_spec, dw_dy_spec, dw_dz_spec
    else:
        du_dx, du_dy, du_dz = du_dx_weno, load_memmap(os.path.join(data_dir, 'deriv_weno_u_dy.npy')), load_memmap(os.path.join(data_dir, 'deriv_weno_u_dz.npy'))
        dv_dx, dv_dy, dv_dz = load_memmap(os.path.join(data_dir, 'deriv_weno_v_dx.npy')), dv_dy_weno, load_memmap(os.path.join(data_dir, 'deriv_weno_v_dz.npy'))
        dw_dx, dw_dy, dw_dz = load_memmap(os.path.join(data_dir, 'deriv_weno_w_dx.npy')), load_memmap(os.path.join(data_dir, 'deriv_weno_w_dy.npy')), dw_dz_weno
    lap_u, lap_v, lap_w = load_memmap(os.path.join(data_dir, 'laplacian_spectral_u.npy')), load_memmap(os.path.join(data_dir, 'laplacian_spectral_v.npy')), load_memmap(os.path.join(data_dir, 'laplacian_spectral_w.npy'))
    ddt_u, ddt_v, ddt_w = load_memmap(os.path.join(data_dir, 'temporal_derivative_u.npy')), load_memmap(os.path.join(data_dir, 'temporal_derivative_v.npy')), load_memmap(os.path.join(data_dir, 'temporal_derivative_w.npy'))
    nu_avg = (estimate_nu_zero_intercept(ddt_u, lap_u) + estimate_nu_zero_intercept(ddt_v, lap_v) + estimate_nu_zero_intercept(ddt_w, lap_w)) / 3.0
    feature_names, feature_paths = [], []
    feature_names.append('constant'); feature_paths.append(save_constant_feature(data_dir, (T, Nx, Ny, Nz), 'feature_constant'))
    adv_u_path, adv_v_path, adv_w_path = os.path.join(data_dir, 'feature_advection_u.npy'), os.path.join(data_dir, 'feature_advection_v.npy'), os.path.join(data_dir, 'feature_advection_w.npy')
    adv_u_mm, adv_v_mm, adv_w_mm = open_out_memmap(adv_u_path, (T, Nx, Ny, Nz)), open_out_memmap(adv_v_path, (T, Nx, Ny, Nz)), open_out_memmap(adv_w_path, (T, Nx, Ny, Nz))
    for t in range(T):
        adv_u_mm[t], adv_v_mm[t], adv_w_mm[t] = compute_advection_components_t(u_mem[t], v_mem[t], w_mem[t], du_dx[t], du_dy[t], du_dz[t], dv_dx[t], dv_dy[t], dv_dz[t], dw_dx[t], dw_dy[t], dw_dz[t])
    del adv_u_mm, adv_v_mm, adv_w_mm
    feature_names.extend(['advection_u', 'advection_v', 'advection_w']); feature_paths.extend([adv_u_path, adv_v_path, adv_w_path])
    feature_names.extend(['laplacian_u', 'laplacian_v', 'laplacian_w']); feature_paths.extend([os.path.join(data_dir, 'laplacian_spectral_u.npy'), os.path.join(data_dir, 'laplacian_spectral_v.npy'), os.path.join(data_dir, 'laplacian_spectral_w.npy')])
    feature_names.extend(['grad_rho_prime_dx', 'grad_rho_prime_dy', 'grad_rho_prime_dz']); feature_paths.extend([os.path.join(data_dir, 'deriv_spectral_rho_prime_dx.npy'), os.path.join(data_dir, 'deriv_spectral_rho_prime_dy.npy'), os.path.join(data_dir, 'deriv_spectral_rho_prime_dz.npy')])
    dke_dx_path, dke_dy_path, dke_dz_path = os.path.join(data_dir, 'feature_grad_ke_dx.npy'), os.path.join(data_dir, 'feature_grad_ke_dy.npy'), os.path.join(data_dir, 'feature_grad_ke_dz.npy')
    dke_dx_mm, dke_dy_mm, dke_dz_mm = open_out_memmap(dke_dx_path, (T, Nx, Ny, Nz)), open_out_memmap(dke_dy_path, (T, Nx, Ny, Nz)), open_out_memmap(dke_dz_path, (T, Nx, Ny, Nz))
    for t in range(T):
        dke_dx_mm[t], dke_dy_mm[t], dke_dz_mm[t] = compute_grad_ke_components_t(u_mem[t], v_mem[t], w_mem[t], du_dx[t], dv_dx[t], dw_dx[t], du_dy[t], dv_dy[t], dw_dy[t], du_dz[t], dv_dz[t], dw_dz[t])
    del dke_dx_mm, dke_dy_mm, dke_dz_mm
    feature_names.extend(['grad_ke_dx', 'grad_ke_dy', 'grad_ke_dz']); feature_paths.extend([dke_dx_path, dke_dy_path, dke_dz_path])
    rhop2_grad_dx_path, rhop2_grad_dy_path, rhop2_grad_dz_path = os.path.join(data_dir, 'feature_grad_rho2_dx.npy'), os.path.join(data_dir, 'feature_grad_rho2_dy.npy'), os.path.join(data_dir, 'feature_grad_rho2_dz.npy')
    gdx_mm, gdy_mm, gdz_mm = open_out_memmap(rhop2_grad_dx_path, (T, Nx, Ny, Nz)), open_out_memmap(rhop2_grad_dy_path, (T, Nx, Ny, Nz)), open_out_memmap(rhop2_grad_dz_path, (T, Nx, Ny, Nz))
    for t in range(T):
        rp = rhop_mem[t]
        gdx_mm[t], gdy_mm[t], gdz_mm[t] = (2.0 * rp * drhop_dx_spec[t]), (2.0 * rp * drhop_dy_spec[t]), (2.0 * rp * drhop_dz_spec[t])
    del gdx_mm, gdy_mm, gdz_mm
    feature_names.extend(['grad_rho2_dx', 'grad_rho2_dy', 'grad_rho2_dz']); feature_paths.extend([rhop2_grad_dx_path, rhop2_grad_dy_path, rhop2_grad_dz_path])
    div_path = os.path.join(data_dir, 'feature_divergence.npy')
    div_mm = open_out_memmap(div_path, (T, Nx, Ny, Nz))
    for t in range(T): div_mm[t] = compute_divergence_t(du_dx, dv_dy, dw_dz, t)
    del div_mm
    grad_div_paths = compute_grad_divergence_spectral(data_dir, load_memmap(div_path), 1.0, 1.0, 1.0, 'feature_grad_div')
    feature_names.extend(['grad_div_dx', 'grad_div_dy', 'grad_div_dz']); feature_paths.extend([grad_div_paths['grad_div_dx'], grad_div_paths['grad_div_dy'], grad_div_paths['grad_div_dz']])
    feature_names.append('rho_prime'); feature_paths.append(os.path.join(data_dir, 'standardized_rho_prime.npy'))
    urp_path, vrp_path, wrp_path = os.path.join(data_dir, 'feature_u_times_rho_prime.npy'), os.path.join(data_dir, 'feature_v_times_rho_prime.npy'), os.path.join(data_dir, 'feature_w_times_rho_prime.npy')
    urp_mm, vrp_mm, wrp_mm = open_out_memmap(urp_path, (T, Nx, Ny, Nz)), open_out_memmap(vrp_path, (T, Nx, Ny, Nz)), open_out_memmap(wrp_path, (T, Nx, Ny, Nz))
    for t in range(T):
        rp = rhop_mem[t]
        urp_mm[t], vrp_mm[t], wrp_mm[t] = (u_mem[t] * rp), (v_mem[t] * rp), (w_mem[t] * rp)
    del urp_mm, vrp_mm, wrp_mm
    feature_names.extend(['u_times_rho_prime', 'v_times_rho_prime', 'w_times_rho_prime']); feature_paths.extend([urp_path, vrp_path, wrp_path])
    rdux_path, rdvy_path, rdwz_path = os.path.join(data_dir, 'feature_rho_prime_du_dx.npy'), os.path.join(data_dir, 'feature_rho_prime_dv_dy.npy'), os.path.join(data_dir, 'feature_rho_prime_dw_dz.npy')
    rdux_mm, rdvy_mm, rdwz_mm = open_out_memmap(rdux_path, (T, Nx, Ny, Nz)), open_out_memmap(rdvy_path, (T, Nx, Ny, Nz)), open_out_memmap(rdwz_path, (T, Nx, Ny, Nz))
    for t in range(T):
        rp = rhop_mem[t]
        rdux_mm[t], rdvy_mm[t], rdwz_mm[t] = (rp * du_dx[t]), (rp * dv_dy[t]), (rp * dw_dz[t])
    del rdux_mm, rdvy_mm, rdwz_mm
    feature_names.extend(['rho_prime_du_dx', 'rho_prime_dv_dy', 'rho_prime_dw_dz']); feature_paths.extend([rdux_path, rdvy_path, rdwz_path])
    np.savez(os.path.join(data_dir, 'feature_library_manifest_step5.npz'), feature_names=np.array(feature_names, dtype='U'), feature_paths=np.array(feature_paths, dtype='U'), selected_first_derivative_scheme=np.array(scheme, dtype='U'), nu_avg=np.float64(nu_avg))
    res_u_path, res_v_path, res_w_path = os.path.join(data_dir, 'residual_u.npy'), os.path.join(data_dir, 'residual_v.npy'), os.path.join(data_dir, 'residual_w.npy')
    res_u_mm, res_v_mm, res_w_mm = open_out_memmap(res_u_path, (T, Nx, Ny, Nz)), open_out_memmap(res_v_path, (T, Nx, Ny, Nz)), open_out_memmap(res_w_path, (T, Nx, Ny, Nz))
    grad_spec = {'u_dx': du_dx_spec, 'u_dy': du_dy_spec, 'u_dz': du_dz_spec, 'v_dx': dv_dx_spec, 'v_dy': dv_dy_spec, 'v_dz': dv_dz_spec, 'w_dx': dw_dx_spec, 'w_dy': dw_dy_spec, 'w_dz': dw_dz_spec}
    for t in range(T):
        res_u_mm[t], res_v_mm[t], res_w_mm[t] = (ddt_u[t] + load_memmap(adv_u_path)[t] - nu_avg * lap_u[t]), (ddt_v[t] + load_memmap(adv_v_path)[t] - nu_avg * lap_v[t]), (ddt_w[t] + load_memmap(adv_w_path)[t] - nu_avg * lap_w[t])
    del res_u_mm, res_v_mm, res_w_mm
    res_u_mem, res_v_mem, res_w_mem = load_memmap(res_u_path), load_memmap(res_v_path), load_memmap(res_w_path)
    nbins = 200
    bins_u, bins_v, bins_w = np.linspace(-1.0, 1.0, nbins + 1), np.linspace(-1.0, 1.0, nbins + 1), np.linspace(-1.0, 1.0, nbins + 1)
    counts_u, counts_v, counts_w = np.zeros(nbins), np.zeros(nbins), np.zeros(nbins)
    for t in range(T):
        hu, _ = np.histogram(res_u_mem[t].ravel(), bins=bins_u); hv, _ = np.histogram(res_v_mem[t].ravel(), bins=bins_v); hw, _ = np.histogram(res_w_mem[t].ravel(), bins=bins_w)
        counts_u += hu; counts_v += hv; counts_w += hw
    plot_path = os.path.join(data_dir, 'residuals_1_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.png')
    plot_residuals(res_u_mem[0, :, :, Nz // 2], res_v_mem[0, :, :, Nz // 2], res_w_mem[0, :, :, Nz // 2], counts_u, counts_v, counts_w, bins_u, bins_v, bins_w, plot_path)
    print(plot_path)