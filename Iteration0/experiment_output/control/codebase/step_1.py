# filename: codebase/step_1.py
import sys
import os
sys.path.insert(0, os.path.abspath("codebase"))
import numpy as np
import os

def compute_rho_prime(rho):
    """
    Compute the density perturbation field rho_prime from the raw density rho.

    Parameters
    ----------
    rho : numpy.ndarray
        The raw density field with shape (T, Nx, Ny, Nz), where T is the number
        of time slices and Nx, Ny, Nz are the spatial grid sizes. The domain
        is periodic with box size L = 1 (arbitrary units). The raw density is
        assumed to have a mean near 1.0, representative of a nearly incompressible,
        low-Mach system.

    Returns
    -------
    numpy.ndarray
        The density perturbation rho_prime = rho - 1.0 with the same shape as rho.
        Units: dimensionless, as it represents deviations from the unit mean density.

    Notes
    -----
    This function assumes that the density field is close to unity everywhere,
    consistent with the Boussinesq or low-Mach approximation. The subtraction
    of 1.0 normalizes the density to highlight small fluctuations that can be
    used in subsequent feature generation (e.g., buoyancy proxies).
    """
    return rho - 1.0


def global_stats(arr):
    """
    Compute global statistics (mean, standard deviation, minimum, maximum) for a field.

    Parameters
    ----------
    arr : numpy.ndarray
        The input field over all time and spatial points. Expected shape is (T, Nx, Ny, Nz),
        but any shape is accepted; statistics are computed over all elements.

    Returns
    -------
    dict
        A dictionary with keys 'mean', 'std', 'min', 'max'. Values are Python floats.

    Notes
    -----
    - Mean and standard deviation are computed over the entire array to capture
      global characteristics across both time and space.
    - Units: The returned statistics inherit the units of the input array.
      In this project, standardized fields will become unitless by construction.
    """
    m = float(np.mean(arr))
    s = float(np.std(arr))
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    return {"mean": m, "std": s, "min": mn, "max": mx}


def standardize(arr, mean, std, eps=1e-12):
    """
    Standardize an array using provided global mean and standard deviation.

    Parameters
    ----------
    arr : numpy.ndarray
        Input array to standardize.
    mean : float
        Global mean of the array to subtract.
    std : float
        Global standard deviation of the array to divide by.
    eps : float, optional
        Small positive number to prevent division by zero if std is extremely small.

    Returns
    -------
    numpy.ndarray
        Standardized array with approximately zero mean and unit variance. The output
        has the same shape as the input array. Units are removed by construction.

    Notes
    -----
    The standardization is defined as (arr - mean) / max(std, eps). This ensures
    numerical stability and prevents invalid operations when the input variance is
    vanishingly small.
    """
    denom = std if std > eps else eps
    return (arr - mean) / denom


def print_stats_report(title, stats_dict):
    """
    Print a concise statistical report for a field.

    Parameters
    ----------
    title : str
        Descriptive title of the field, e.g., "u (raw)" or "rho_prime (standardized)".
    stats_dict : dict
        Dictionary produced by global_stats with keys 'mean', 'std', 'min', 'max'.

    Returns
    -------
    None

    Notes
    -----
    This function formats the numerical summaries to be easily interpretable.
    """
    print(title + " - mean: " + str(stats_dict["mean"]) + ", std: " + str(stats_dict["std"]) + ", min: " + str(stats_dict["min"]) + ", max: " + str(stats_dict["max"]))


if __name__ == '__main__':
    data_path = "/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Brandeis/Fluids/data/system.npy"
    data_dir = "data"
    try:
        data = np.load(data_path)
    except Exception as e:
        print("Failed to load data from path: " + data_path)
        print("Error: " + str(e))
        raise

    if data.ndim != 5:
        print("Unexpected data dimensionality. Expected 5D array with shape (T, 4, Nx, Ny, Nz). Got ndim = " + str(data.ndim))
        print("Actual shape: " + str(data.shape))
        raise RuntimeError("Invalid input data shape.")
    T, C, Nx, Ny, Nz = data.shape
    print("Loaded data with shape " + str(data.shape) + " and dtype " + str(data.dtype))
    if C != 4:
        print("Unexpected number of channels. Expected 4 (u, v, w, rho). Got " + str(C))
        raise RuntimeError("Invalid number of variables in input data.")

    u = data[:, 0, :, :, :]
    v = data[:, 1, :, :, :]
    w = data[:, 2, :, :, :]
    rho = data[:, 3, :, :, :]
    del data

    rho_global_mean = float(np.mean(rho))
    print("Raw rho global mean (should be near 1.0): " + str(rho_global_mean))

    rho_prime = compute_rho_prime(rho)
    del rho

    stats_u_raw = global_stats(u)
    stats_v_raw = global_stats(v)
    stats_w_raw = global_stats(w)
    stats_rhop_raw = global_stats(rho_prime)

    print_stats_report("u (raw)", stats_u_raw)
    print_stats_report("v (raw)", stats_v_raw)
    print_stats_report("w (raw)", stats_w_raw)
    print_stats_report("rho_prime (raw)", stats_rhop_raw)

    mu_u = stats_u_raw["mean"]
    mu_v = stats_v_raw["mean"]
    mu_w = stats_w_raw["mean"]
    mu_rhop = stats_rhop_raw["mean"]
    sigma_u = stats_u_raw["std"] if stats_u_raw["std"] > 1e-12 else 1e-12
    sigma_v = stats_v_raw["std"] if stats_v_raw["std"] > 1e-12 else 1e-12
    sigma_w = stats_w_raw["std"] if stats_w_raw["std"] > 1e-12 else 1e-12
    sigma_rhop = stats_rhop_raw["std"] if stats_rhop_raw["std"] > 1e-12 else 1e-12

    u_std = standardize(u, mu_u, sigma_u).astype(np.float32)
    v_std = standardize(v, mu_v, sigma_v).astype(np.float32)
    w_std = standardize(w, mu_w, sigma_w).astype(np.float32)
    rhop_std = standardize(rho_prime, mu_rhop, sigma_rhop).astype(np.float32)
    del u, v, w, rho_prime

    stats_u_std = global_stats(u_std)
    stats_v_std = global_stats(v_std)
    stats_w_std = global_stats(w_std)
    stats_rhop_std = global_stats(rhop_std)

    print_stats_report("u (standardized)", stats_u_std)
    print_stats_report("v (standardized)", stats_v_std)
    print_stats_report("w (standardized)", stats_w_std)
    print_stats_report("rho_prime (standardized)", stats_rhop_std)

    path_u = os.path.join(data_dir, "standardized_u.npy")
    path_v = os.path.join(data_dir, "standardized_v.npy")
    path_w = os.path.join(data_dir, "standardized_w.npy")
    path_rhop = os.path.join(data_dir, "standardized_rho_prime.npy")
    np.save(path_u, u_std)
    np.save(path_v, v_std)
    np.save(path_w, w_std)
    np.save(path_rhop, rhop_std)

    print("Saved standardized u to " + path_u)
    print("Saved standardized v to " + path_v)
    print("Saved standardized w to " + path_w)
    print("Saved standardized rho_prime to " + path_rhop)

    stats_path = os.path.join(data_dir, "standardization_stats.npz")
    np.savez(
        stats_path,
        mu_u=np.float64(mu_u),
        sigma_u=np.float64(sigma_u),
        mu_v=np.float64(mu_v),
        sigma_v=np.float64(sigma_v),
        mu_w=np.float64(mu_w),
        sigma_w=np.float64(sigma_w),
        mu_rho_prime=np.float64(mu_rhop),
        sigma_rho_prime=np.float64(sigma_rhop),
        rho_global_mean=np.float64(rho_global_mean),
        T=np.int64(T),
        Nx=np.int64(Nx),
        Ny=np.int64(Ny),
        Nz=np.int64(Nz)
    )
    print("Saved standardization statistics to " + stats_path)