# -*- coding: utf-8 -*-
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

# =========================================================
# User paths
# =========================================================
even_dir = r"exper/0105 3 CGLS_even"
odd_dir  = r"exper/0105 3 CGLS_odd"
out_dir  = r"exper/FSC"
os.makedirs(out_dir, exist_ok=True)

tag = "0105_3"  # tag for output filenames

# =========================================================
# Load 3D volume (selected slice range)
# =========================================================
def load_volume(folder, start_idx=200, end_idx=400):
    """
    Load slice_XXXX.tif files from start_idx to end_idx (inclusive).
    Returns volume with shape (Nz, Ny, Nx) as float32.
    """
    files = sorted([
        f for f in os.listdir(folder)
        if f.startswith("slice_") and f.endswith(".tif")
    ])

    target_files = []
    for f in files:
        try:
            idx = int(f.split("_")[1].split(".")[0])
        except Exception:
            continue
        if start_idx <= idx <= end_idx:
            target_files.append(f)

    target_files = sorted(target_files)
    if len(target_files) == 0:
        raise RuntimeError(
            f"No slices found in range {start_idx:04d}-{end_idx:04d} in {folder}"
        )

    volume = []
    print(f"Loading {len(target_files)} slices from {folder}...")
    for f in target_files:
        img = cv2.imread(os.path.join(folder, f), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Failed to read {os.path.join(folder, f)}")
        volume.append(img.astype(np.float32))

    volume = np.stack(volume, axis=0)  # (Z, Y, X)
    return volume


print("Loading volumes...")
vol_even = load_volume(even_dir, start_idx=200, end_idx=400)
vol_odd  = load_volume(odd_dir,  start_idx=200, end_idx=400)

if vol_even.shape != vol_odd.shape:
    raise ValueError(
        f"Shape mismatch: even {vol_even.shape} vs odd {vol_odd.shape}"
    )

Nz, Ny, Nx = vol_even.shape
print(f"Volume shape: Nz={Nz}, Ny={Ny}, Nx={Nx}")

# =========================================================
# Mean removal
# =========================================================
vol_even -= vol_even.mean()
vol_odd  -= vol_odd.mean()

# =========================================================
# 3D FFT (with fftshift)
# =========================================================
print("Computing 3D FFTs...")
F_even = np.fft.fftshift(np.fft.fftn(vol_even))
F_odd  = np.fft.fftshift(np.fft.fftn(vol_odd))

# =========================================================
# Frequency grid (normalized to Nyquist frequency)
# =========================================================
kx = np.fft.fftshift(np.fft.fftfreq(Nx))
ky = np.fft.fftshift(np.fft.fftfreq(Ny))
kz = np.fft.fftshift(np.fft.fftfreq(Nz))

# Meshgrid aligned to volume shape (Nz, Ny, Nx)
kz3, ky3, kx3 = np.meshgrid(kz, ky, kx, indexing="ij")
k_radius = np.sqrt(kx3**2 + ky3**2 + kz3**2)

k_nyquist = 0.5
k_norm = k_radius / k_nyquist  # normalized frequency (0–1)

print("F_even shape :", F_even.shape)
print("k_norm shape :", k_norm.shape)

if F_even.shape != k_norm.shape:
    raise RuntimeError(
        "Shape mismatch between FFT volume and frequency grid."
    )

# =========================================================
# FSC + 1/2-bit threshold
# =========================================================
nbins = min(Nx, Ny, Nz) // 2
bins = np.linspace(0, 1.0, nbins + 1)

fsc = np.zeros(nbins, dtype=np.float64)
freq = np.zeros(nbins, dtype=np.float64)
halfbit = np.zeros(nbins, dtype=np.float64)

print("Calculating FSC...")

for i in range(nbins):
    mask = (k_norm >= bins[i]) & (k_norm < bins[i + 1])
    Ns = np.count_nonzero(mask)

    if Ns < 10:
        fsc[i] = np.nan
        halfbit[i] = np.nan
        freq[i] = 0.5 * (bins[i] + bins[i + 1])
        continue

    # Complex cross-correlation in frequency shell
    num = np.sum(F_even[mask] * np.conj(F_odd[mask]))
    den = np.sqrt(
        np.sum(np.abs(F_even[mask]) ** 2) *
        np.sum(np.abs(F_odd[mask]) ** 2)
    )

    fsc[i] = (np.abs(num) / den) if den != 0 else np.nan
    freq[i] = 0.5 * (bins[i] + bins[i + 1])

    # 1/2-bit threshold (van Heel & Schatz)
    halfbit[i] = (
        (0.2071 + 1.9102 / np.sqrt(Ns)) /
        (1.2071 + 1.9102 / np.sqrt(Ns))
    )

# =========================================================
# Save results
# =========================================================
npy_path = os.path.join(out_dir, f"FSC_curve_{tag}.npy")
np.save(npy_path, np.vstack([freq, fsc, halfbit]))

csv_path = os.path.join(out_dir, f"FSC_curve_{tag}.csv")
with open(csv_path, "w", encoding="utf-8") as f:
    f.write("SpatialFrequency_Nyquist,FSC,HalfBit\n")
    for x, y, h in zip(freq, fsc, halfbit):
        f.write(f"{x:.6f},{y:.6f},{h:.6f}\n")

# =========================================================
# Plot results
# =========================================================
plt.figure(figsize=(6, 4))
plt.plot(freq, fsc, lw=2, label="FSC")
plt.plot(freq, halfbit, "r--", lw=2, label="1/2-bit threshold")

plt.xlabel("Spatial frequency / Nyquist")
plt.ylabel("FSC")
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()

png_path = os.path.join(out_dir, f"FSC_halfbit_{tag}.png")
plt.savefig(png_path, dpi=300)
plt.close()

print("FSC (1/2-bit) computation completed.")
print("Saved outputs:")
print(" -", npy_path)
print(" -", csv_path)
print(" -", png_path)