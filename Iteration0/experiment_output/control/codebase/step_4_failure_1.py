# filename: codebase/step_4.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os
import time
from datetime import datetime
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt

def load_memmap(path):
    return np.load(path, mmap_mode='r')

def compute_divergence_at_time(t, du_dx_path, dv_dy_path, dw_dz_path):
    du_dx = load_memmap(du_dx_path)[t]
    dv_dy = load_memmap(dv_dy_path)[t]
    dw_dz = load_memmap(dw_dz_path)[t]
    divu = (du_dx + dv_dy + dw_dz).astype(np.float32, copy=False)
    return divu

def compute_velocity_gradient_energy_spectral_at_time(t, paths_dict):
    u_dx = load_memmap(paths_dict['u_dx'])[t]
    u_dy = load_memmap(paths_dict['u_dy'])[t]
    u_dz = load_memmap(paths_dict['u_dz'])[t]
    v_dx = load_memmap(paths_dict['v_dx'])[t]
    v_dy = load_memmap(paths_dict['v_dy'])[t]
    v_dz = load_memmap(paths_dict['v_dz'])[t]
    w_dx = load_memmap(paths_dict['w_dx'])[t]
    w_dy = load_memmap(paths_dict['w_dy'])[t]
    w_dz = load_memmap(paths_dict['w_dz'])[t]
    G2 = (u_dx * u_dx + u_dy * u_dy + u_dz * u_dz + v_dx * v_dx + v_dy * v_dy + v_dz * v_dz + w_dx * w_dx + w_dy * w_dy + w_dz * w_dz).astype(np.float32, copy=False)
    return G2

def accumulate_stats(div_arr, mask=None):
    if mask is None:
        flat = div_arr.ravel()
    else:
        flat = div_arr[mask].ravel()
    if flat.size == 0:
        return 0.0, 0.0, 0
    sumsq = float(np.sum(flat * flat))
    maxabs = float(np.max(np.abs(flat)))
    count = int(flat.size)
    return sumsq, maxabs, count

def build_hist_counts_over_dataset(T, div_paths, bins):
    counts_spec = np.zeros(bins.size - 1, dtype=np.float64)
    counts_weno = np.zeros(bins.size - 1, dtype=np.float64)
    for t in range(T):
        div_spec = compute_divergence_at_time(t, div_paths['spec']['du_dx'], div_paths['spec']['dv_dy'], div_paths['spec']['dw_dz'])
        div_weno = compute_divergence_at_time(t, div_paths['weno']['du_dx'], div_paths['weno']['dv_dy'], div_paths['weno']['dw_dz'])
        c_s, _ = np.histogram(div_spec.ravel(), bins=bins)
        c_w, _ = np.histogram(div_weno.ravel(), bins=bins)
        counts_spec += c_s.astype(np.float64)
        counts_weno += c_w.astype(np.float64)
    return counts_spec, counts_weno

def plot_divergence_benchmark(slice_spec, slice_weno, bins, counts_spec, counts_weno, save_path):
    abs_p99_spec = float(np.percentile(np.abs(slice_spec).ravel(), 99.0))
    abs_p99_weno = float(np.percentile(np.abs(slice_weno).ravel(), 99.0))
    vmax = max(abs_p99_spec, abs_p99_weno)
    if not np.isfinite(vmax) or vmax <= 0.0:
        vmax = 1.0
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))
    im0 = axes[0].imshow(slice_spec.T, origin='lower', extent=[0.0, 1.0, 0.0, 1.0], cmap='coolwarm', vmin=-vmax, vmax=vmax, aspect='auto')
    axes[0].set_title('Divergence Spectral (t=0, z mid)')
    axes[0].set_xlabel('x [a.u.]')
    axes[0].set_ylabel('y [a.u.]')
    axes[0].grid(True, linestyle='--', alpha=0.3)
    cb0 = plt.colorbar(im0, ax=axes[0])
    cb0.set_label('divergence [a.u.^-1]')
    im1 = axes[1].imshow(slice_weno.T, origin='lower', extent=[0.0, 1.0, 0.0, 1.0], cmap='coolwarm', vmin=-vmax, vmax=vmax, aspect='auto')
    axes[1].set_title('Divergence WENO5 (t=0, z mid)')
    axes[1].set_xlabel('x [a.u.]')
    axes[1].set_ylabel('y [a.u.]
    axes[1].grid(True, linestyle='--', alpha=0.3)
    cb1 = plt.colorbar(im1, ax=axes[1])
    cb1.set_label('divergence [a.u.^-1]')
    centers = 0.5 * (bins[:-1] + bins[1:])
    axes[2].plot(centers, counts_spec, '-', linewidth=1.8, label='Spectral')
    axes[2].plot(centers, counts_weno, '-', linewidth=1.8, label='WENO5')
    axes[2].set_yscale('log')
    axes[2].set_title('Divergence Distribution (all time-space)')
    axes[2].set_xlabel('divergence [a.u.^-1]')
    axes[2].set_ylabel('count')
    axes[2].grid(True, linestyle='--', alpha=0.3)
    axes[2].legend(loc='best', frameon=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)

def print_summary(title, rms_all_spec, max_all_spec, rms_all_weno, max_all_weno, rms_out_spec, max_out_spec, rms_out_weno, max_out_weno, total_points, out_count):
    print(title)
    print('Global domain points: ' + str(total_points) + ', Outlier points (aggregated): ' + str(out_count) + ', Outlier fraction: ' + str(float(out_count) / float(total_points)))
    print('Spectral divergence - RMS (all): ' + str(rms_all_spec) + ', Max|.| (all): ' + str(max_all_spec))
    print('WENO5 divergence   - RMS (all): ' + str(rms_all_weno) + ', Max|.| (all): ' + str(max_all_weno))
    print('Spectral divergence - RMS (outliers): ' + str(rms_out_spec) + ', Max|.| (outliers): ' + str(max_out_spec))
    print('WENO5 divergence   - RMS (outliers): ' + str(rms_out_weno) + ', Max|.| (outliers): ' + str(max_out_weno))

if __name__ == '__main__':
    data_dir = 'data'
    spec_paths = {'u_dx': os.path.join(data_dir, 'deriv_spectral_u_dx.npy'), 'u_dy': os.path.join(data_dir, 'deriv_spectral_u_dy.npy'), 'u_dz': os.path.join(data_dir, 'deriv_spectral_u_dz.npy'), 'v_dx': os.path.join(data_dir, 'deriv_spectral_v_dx.npy'), 'v_dy': os.path.join(data_dir, 'deriv_spectral_v_dy.npy'), 'v_dz': os.path.join(data_dir, 'deriv_spectral_v_dz.npy'), 'w_dx': os.path.join(data_dir, 'deriv_spectral_w_dx.npy'), 'w_dy': os.path.join(data_dir, 'deriv_spectral_w_dy.npy'), 'w_dz': os.path.join(data_dir, 'deriv_spectral_w_dz.npy')}
    weno_paths = {'u_dx': os.path.join(data_dir, 'deriv_weno_u_dx.npy'), 'u_dy': os.path.join(data_dir, 'deriv_weno_u_dy.npy'), 'u_dz': os.path.join(data_dir, 'deriv_weno_u_dz.npy'), 'v_dx': os.path.join(data_dir, 'deriv_weno_v_dx.npy'), 'v_dy': os.path.join(data_dir, 'deriv_weno_v_dy.npy'), 'v_dz': os.path.join(data_dir, 'deriv_weno_v_dz.npy'), 'w_dx': os.path.join(data_dir, 'deriv_weno_w_dx.npy'), 'w_dy': os.path.join(data_dir, 'deriv_weno_w_dy.npy'), 'w_dz': os.path.join(data_dir, 'deriv_weno_w_dz.npy')}
    spec_div_components = {'du_dx': spec_paths['u_dx'], 'dv_dy': spec_paths['v_dy'], 'dw_dz': spec_paths['w_dz']}
    weno_div_components = {'du_dx': weno_paths['u_dx'], 'dv_dy': weno_paths['v_dy'], 'dw_dz': weno_paths['w_dz']}
    grad_energy_components_spec = {'u_dx': spec_paths['u_dx'], 'u_dy': spec_paths['u_dy'], 'u_dz': spec_paths['u_dz'], 'v_dx': spec_paths['v_dx'], 'v_dy': spec_paths['v_dy'], 'v_dz': spec_paths['v_dz'], 'w_dx': spec_paths['w_dx'], 'w_dy': spec_paths['w_dy'], 'w_dz': spec_paths['w_dz']}
    du_spec_mmap = load_memmap(spec_div_components['du_dx'])
    T, Nx, Ny, Nz = du_spec_mmap.shape
    total_points = int(T) * int(Nx) * int(Ny) * int(Nz)
    sumsq_all_spec = 0.0
    sumsq_all_weno = 0.0
    maxabs_all_spec = 0.0
    maxabs_all_weno = 0.0
    sumsq_out_spec = 0.0
    sumsq_out_weno = 0.0
    maxabs_out_spec = 0.0
    maxabs_out_weno = 0.0
    out_count_total = 0
    global_maxabs_for_bins = 0.0
    for t in range(T):
        div_spec_t = compute_divergence_at_time(t, spec_div_components['du_dx'], spec_div_components['dv_dy'], spec_div_components['dw_dz'])
        div_weno_t = compute_divergence_at_time(t, weno_div_components['du_dx'], weno_div_components['dv_dy'], weno_div_components['dw_dz'])
        s_spec, m_spec, c_spec = accumulate_stats(div_spec_t, None)
        s_weno, m_weno, c_weno = accumulate_stats(div_weno_t, None)
        sumsq_all_spec += s_spec
        sumsq_all_weno += s_weno
        if m_spec > maxabs_all_spec: maxabs_all_spec = m_spec
        if m_weno > maxabs_all_weno: maxabs_all_weno = m_weno
        if m_spec > global_maxabs_for_bins: global_maxabs_for_bins = m_spec
        if m_weno > global_maxabs_for_bins: global_maxabs_for_bins = m_weno
        G2_t = compute_velocity_gradient_energy_spectral_at_time(t, grad_energy_components_spec)
        thresh = float(np.percentile(G2_t.ravel(), 99.9))
        mask_t = G2_t >= thresh
        s_spec_out, m_spec_out, c_out = accumulate_stats(div_spec_t, mask_t)
        s_weno_out, m_weno_out, _ = accumulate_stats(div_weno_t, mask_t)
        sumsq_out_spec += s_spec_out
        sumsq_out_weno += s_weno_out
        out_count_total += c_out
        if m_spec_out > maxabs_out_spec: maxabs_out_spec = m_spec_out
        if m_weno_out > maxabs_out_weno: maxabs_out_weno = m_weno_out
    rms_all_spec = float(np.sqrt(sumsq_all_spec / float(total_points)))
    rms_all_weno = float(np.sqrt(sumsq_all_weno / float(total_points)))
    if out_count_total > 0:
        rms_out_spec = float(np.sqrt(sumsq_out_spec / float(out_count_total)))
        rms_out_weno = float(np.sqrt(sumsq_out_weno / float(out_count_total)))
    else:
        rms_out_spec = np.nan
        rms_out_weno = np.nan
    print_summary('Divergence Incompressibility Benchmark (Spectral vs WENO5):', rms_all_spec, maxabs_all_spec, rms_all_weno, maxabs_all_weno, rms_out_spec, maxabs_out_spec, rms_out_weno, maxabs_out_weno, total_points, out_count_total)
    vcap = min(global_maxabs_for_bins, 5.0 * max(rms_all_spec, rms_all_weno))
    if not np.isfinite(vcap) or vcap <= 0.0: vcap = 1.0
    nbins = 200
    bins = np.linspace(-vcap, vcap, nbins + 1).astype(np.float64)
    div_paths = {'spec': spec_div_components, 'weno': weno_div_components}
    counts_spec, counts_weno = build_hist_counts_over_dataset(T, div_paths, bins)
    t_plot = 0
    z_mid = Nz // 2
    div_spec_slice = compute_divergence_at_time(t_plot, spec_div_components['du_dx'], spec_div_components['dv_dy'], spec_div_components['dw_dz'])[:, :, z_mid]
    div_weno_slice = compute_divergence_at_time(t_plot, weno_div_components['du_dx'], weno_div_components['dv_dy'], weno_div_components['dw_dz'])[:, :, z_mid]
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    plot_path = os.path.join(data_dir, 'divergence_benchmark_1_' + ts + '.png')
    plot_divergence_benchmark(div_spec_slice, div_weno_slice, bins, counts_spec, counts_weno, plot_path)
    print(plot_path)