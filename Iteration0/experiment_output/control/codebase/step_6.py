# filename: codebase/step_6.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os

def load_manifest(manifest_path):
    data = np.load(manifest_path)
    names = data["feature_names"]
    paths = data["feature_paths"]
    scheme = str(data["selected_first_derivative_scheme"])
    nu_avg = float(data["nu_avg"])
    return {"feature_names": names, "feature_paths": paths, "scheme": scheme, "nu_avg": nu_avg}

def create_memmap(path, shape, dtype=np.float32):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)

def compute_feature_stats_and_standardize_column(feature_path, eps, out_column_view):
    arr = np.load(feature_path, mmap_mode="r")
    flat = arr.reshape(-1)
    m = float(np.mean(flat))
    s = float(np.std(flat))
    denom = s if s > eps else eps
    out_column_view[:] = (flat.astype(np.float32) - np.float32(m)) / np.float32(denom)
    return m, s

def assemble_standardized_feature_matrix(feature_paths, feature_names, data_dir, eps=1e-12):
    first = np.load(str(feature_paths[0]), mmap_mode="r")
    n_samples = int(first.size)
    n_features = int(len(feature_paths))
    theta_path = os.path.join(data_dir, "Theta_feature_matrix_standardized.npy")
    Theta = create_memmap(theta_path, (n_samples, n_features), dtype=np.float32)
    means = np.zeros(n_features, dtype=np.float64)
    stds = np.zeros(n_features, dtype=np.float64)
    for j in range(n_features):
        col_view = Theta[:, j]
        m, s = compute_feature_stats_and_standardize_column(str(feature_paths[j]), eps, col_view)
        means[j] = m
        stds[j] = s
    del Theta
    return {"theta_path": theta_path, "feature_means": means, "feature_stds": stds, "n_samples": n_samples, "n_features": n_features}

def save_feature_standardization_info(path, feature_names, means, stds, eps, theta_shape):
    np.savez(
        path,
        feature_names=feature_names.astype("U"),
        feature_means=means.astype(np.float64),
        feature_stds=stds.astype(np.float64),
        standardization_eps=np.float64(eps),
        theta_shape=np.array(theta_shape, dtype=np.int64)
    )

def flatten_and_save_targets(data_dir):
    du_path = os.path.join(data_dir, "temporal_derivative_u.npy")
    dv_path = os.path.join(data_dir, "temporal_derivative_v.npy")
    dw_path = os.path.join(data_dir, "temporal_derivative_w.npy")
    du = np.load(du_path, mmap_mode="r")
    dv = np.load(dv_path, mmap_mode="r")
    dw = np.load(dw_path, mmap_mode="r")
    shape = du.shape
    u_vec = du.reshape(-1).astype(np.float32)
    v_vec = dv.reshape(-1).astype(np.float32)
    w_vec = dw.reshape(-1).astype(np.float32)
    u_out = os.path.join(data_dir, "targets_u_dot.npy")
    v_out = os.path.join(data_dir, "targets_v_dot.npy")
    w_out = os.path.join(data_dir, "targets_w_dot.npy")
    np.save(u_out, u_vec)
    np.save(v_out, v_vec)
    np.save(w_out, w_vec)
    return {"u_dot_path": u_out, "v_dot_path": v_out, "w_dot_path": w_out, "shapes": shape}

def print_vector_stats(name, vec):
    print(name + " - length: " + str(vec.size) + ", mean: " + str(float(np.mean(vec))) + ", std: " + str(float(np.std(vec))) + ", min: " + str(float(np.min(vec))) + ", max: " + str(float(np.max(vec))))

def verify_standardized_columns(theta_path, feature_names, sample_max=5):
    Theta = np.load(theta_path, mmap_mode="r")
    selected = []
    for idx, nm in enumerate(feature_names):
        if nm != "constant":
            selected.append((idx, nm))
        if len(selected) >= sample_max:
            break
    results = []
    for idx, nm in selected:
        col = Theta[:, idx]
        m = float(np.mean(col))
        s = float(np.std(col))
        results.append((idx, nm, m, s))
    del Theta
    return results

if __name__ == '__main__':
    data_dir = "data"
    manifest_path = os.path.join(data_dir, "feature_library_manifest_step5.npz")
    try:
        manifest = load_manifest(manifest_path)
    except Exception as e:
        print("Failed to load feature library manifest from " + manifest_path)
        print("Error: " + str(e))
        raise
    feature_names = manifest["feature_names"]
    feature_paths = manifest["feature_paths"]
    print("Loaded feature library manifest. Number of features: " + str(len(feature_names)))
    print("Selected first-derivative scheme: " + manifest["scheme"])
    print("Average kinematic viscosity estimate nu_avg: " + str(manifest["nu_avg"]))
    assembly = assemble_standardized_feature_matrix(feature_paths, feature_names, data_dir, eps=1e-12)
    theta_path = assembly["theta_path"]
    feature_means = assembly["feature_means"]
    feature_stds = assembly["feature_stds"]
    n_samples = assembly["n_samples"]
    n_features = assembly["n_features"]
    print("Assembled standardized feature matrix with shape (N_samples, n_features) = (" + str(n_samples) + ", " + str(n_features) + ")")
    info_path = os.path.join(data_dir, "Theta_standardization_info_step6.npz")
    save_feature_standardization_info(info_path, feature_names, feature_means, feature_stds, 1e-12, (n_samples, n_features))
    print("Saved feature standardization info to " + info_path)
    targets = flatten_and_save_targets(data_dir)
    u_vec = np.load(targets["u_dot_path"])
    v_vec = np.load(targets["v_dot_path"])
    w_vec = np.load(targets["w_dot_path"])
    print_vector_stats("Target u_dot", u_vec)
    print_vector_stats("Target v_dot", v_vec)
    print_vector_stats("Target w_dot", w_vec)
    verif = verify_standardized_columns(theta_path, feature_names, sample_max=5)
    for idx, nm, m, s in verif:
        print("Verification - column index " + str(idx) + " (" + str(nm) + "): mean " + str(m) + ", std " + str(s))
    print("Saved standardized feature matrix to " + theta_path)
    print("Saved target vectors to " + targets["u_dot_path"] + ", " + targets["v_dot_path"] + ", " + targets["w_dot_path"])