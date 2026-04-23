# -*- coding: utf-8 -*-
import os
import time
import cv2
import numpy as np
import astra
from pathlib import Path

t_start_all = time.time()

# =========================================================
# 1. Geo-alignment: simple line-edge based CoR estimation
#    - Uses full detector width
#    - Uses g[50:mid], g[mid:-50] strategy
# =========================================================
def estimate_u_offset_px_line_edge(
    folder,
    pattern="TS_*.tif",
    num_proj=800,
    y=500,
):
    folder = Path(folder)
    files = sorted(folder.glob(pattern))
    if len(files) < num_proj:
        raise RuntimeError(f"Not enough files: found {len(files)}, need {num_proj}")

    def smooth1d(v, k=31):
        kernel = np.ones(k, dtype=np.float32) / k
        return np.convolve(v, kernel, mode="same")

    centers = []
    W_ref = None

    print(f"Estimating center-of-rotation offset from {num_proj} projections...")
    for i in range(num_proj):
        img = cv2.imread(str(files[i]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Failed to read: {files[i]}")

        H, W = img.shape
        W_ref = W

        if not (0 <= y < H):
            raise ValueError(f"y={y} out of bounds (H={H})")

        # Extract line profile and smooth
        line = img[y, :].astype(np.float32)
        line = smooth1d(line - np.median(line))

        # Gradient-based edge detection
        g = np.abs(np.gradient(line))
        mid = W // 2

        left_idx  = np.argmax(g[50:mid]) + 50
        right_idx = np.argmax(g[mid:-50]) + mid

        center = 0.5 * (left_idx + right_idx)
        centers.append(center)

    u0_px = float(np.median(centers) - (W_ref / 2.0))
    return u0_px


# =========================================================
# 2. User Input
# =========================================================
input_folder  = os.path.join("exper", "0103 3 rot")
output_folder = os.path.join("exper", "0103 3 SIRT_flatversion")
os.makedirs(output_folder, exist_ok=True)

num_projections = 800
det_rows = 600
det_cols = 2200
det_pixel_mm = 0.02571428571

# Volume size (voxels)
vol_nx, vol_ny, vol_nz = 2200, 2200, 600

# Geometry parameters
SOD, ODD = 171.6, 25
SDD = SOD + ODD

# Angular sampling
total_angle_deg = 368.0
angle_step_deg  = 0.46
assert abs(num_projections * angle_step_deg - total_angle_deg) < 1e-6

angles_deg = np.arange(num_projections, dtype=np.float64) * angle_step_deg
ROT_dir = -1
angles_rad = ROT_dir * np.deg2rad(angles_deg)

# Physical volume size (mm)
vox_mm = det_pixel_mm
vol_x_mm, vol_y_mm, vol_z_mm = vol_nx * vox_mm, vol_ny * vox_mm, vol_nz * vox_mm


# =========================================================
# 3. Geo-alignment: estimate detector offset (u0)
# =========================================================
u0_px = estimate_u_offset_px_line_edge(
    folder=input_folder,
    pattern="TS_*.tif",
    num_proj=num_projections,
    y=500,
)

u_shift_mm = u0_px * det_pixel_mm
print(f"[Geo-align] u0 = {u0_px:.4f} px  ->  {u_shift_mm:.6f} mm")


# =========================================================
# 4. Bad pixel correction + log normalization
# =========================================================
DEV_THRESH  = 100

def ensure_u16(img):
    if img.dtype != np.uint16:
        img = np.clip(img, 0, 65535).astype(np.uint16)
    return img

def bpc_median_3x3(img_u16, dev_thresh):
    med  = cv2.medianBlur(img_u16, 3)
    diff = cv2.absdiff(img_u16, med)
    mask = diff > dev_thresh
    out  = img_u16.copy()
    out[mask] = med[mask]
    return out, int(mask.sum())

dark_path = None
flat_path = None

border_rows_for_flat = 20
air_c0 = int(det_cols * 0.10)
air_c1 = int(det_cols * 0.90)

eps = 1e-5
min_Icorr = 1e-5

proj_memmap_path = os.path.join(output_folder, "projections_float32.memmap")
projections = np.memmap(
    proj_memmap_path, dtype=np.float32, mode='w+',
    shape=(det_rows, num_projections, det_cols)
)

Id = None
If_global = None

if dark_path and os.path.exists(dark_path):
    Id = cv2.imread(dark_path, cv2.IMREAD_UNCHANGED).astype(np.float32)

if flat_path and os.path.exists(flat_path):
    If_global = cv2.imread(flat_path, cv2.IMREAD_UNCHANGED).astype(np.float32)

print("Loading projections with BPC and log normalization...")
t0 = time.time()
total_fixed = 0
If_scalar = None

for i in range(num_projections):
    fn = os.path.join(input_folder, f"TS_{i:04d}.tif")
    img = cv2.imread(fn, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(fn)

    img_u16 = ensure_u16(img)
    img_bpc, fixed = bpc_median_3x3(img_u16, DEV_THRESH)
    total_fixed += fixed

    I = img_bpc.astype(np.float32)
    Id_use = 0.0 if Id is None else Id

    if If_global is not None:
        If_use = If_global
    else:
        if If_scalar is None:
            air_strip = I[:border_rows_for_flat, air_c0:air_c1]
            If_scalar = float(np.median(air_strip))
            print(f"[Log norm] Estimated I0 = {If_scalar:.3f}")
        If_use = If_scalar

    Icorr = (I - Id_use) / (If_use - Id_use + eps)
    Icorr = np.clip(Icorr, min_Icorr, None)

    projections[:, i, :] = (-np.log(Icorr)).astype(np.float32)

print(f"Projection loading time: {time.time()-t0:.1f}s")
print(f"Corrected pixels: {total_fixed:,}")


# =========================================================
# 5. Volume geometry
# =========================================================
vol_geom = astra.create_vol_geom(
    vol_ny, vol_nx, vol_nz,
    -vol_x_mm/2, vol_x_mm/2,
    -vol_y_mm/2, vol_y_mm/2,
    -vol_z_mm/2, vol_z_mm/2
)


# =========================================================
# 6. Projection geometry with offset correction
# =========================================================
vectors = np.zeros((num_projections, 12), dtype=np.float32)

for k, th in enumerate(angles_rad):
    Rz = np.array([
        [ np.cos(th),  np.sin(th), 0.0],
        [-np.sin(th),  np.cos(th), 0.0],
        [ 0.0,         0.0,        1.0]
    ], dtype=np.float64)

    src = Rz @ np.array([0.0, -SOD, 0.0])
    det_center = Rz @ np.array([0.0,  ODD, 0.0])

    u_vec = Rz @ np.array([det_pixel_mm, 0.0, 0.0])
    v_vec = Rz @ np.array([0.0, 0.0, det_pixel_mm])

    det_center = det_center + u_vec * (-u0_px)

    vectors[k, 0:3]   = src.astype(np.float32)
    vectors[k, 3:6]   = det_center.astype(np.float32)
    vectors[k, 6:9]   = u_vec.astype(np.float32)
    vectors[k, 9:12]  = v_vec.astype(np.float32)

proj_geom = astra.create_proj_geom('cone_vec', det_rows, det_cols, vectors)


# =========================================================
# 7. Reconstruction (SIRT_CUDA)
# =========================================================
print("Running SIRT reconstruction...")
sino_id = astra.data3d.create('-proj3d', proj_geom, projections)
rec_id  = astra.data3d.create('-vol', vol_geom, 0)

cfg = astra.astra_dict('SIRT3D_CUDA')
cfg['ProjectionDataId']     = sino_id
cfg['ReconstructionDataId'] = rec_id
cfg['option'] = {'GPUindex': 0, 'MinConstraint':0}

alg_id = astra.algorithm.create(cfg)
astra.algorithm.run(alg_id, iterations=100)

recon = astra.data3d.get(rec_id)


# =========================================================
# 8. Save slices
# =========================================================
print("Saving reconstructed slices...")

for z in range(recon.shape[0]):
    img = recon[z]
    vmin, vmax = img.min(), img.max()
    out = ((img - vmin) / (vmax - vmin + 1e-12) * 65535).astype(np.uint16)
    cv2.imwrite(os.path.join(output_folder, f"slice_{z:04d}.tif"), out)

cross = recon[:, :, vol_nx // 2]
vmin, vmax = cross.min(), cross.max()
cross_out = ((cross - vmin) / (vmax - vmin + 1e-12) * 65535).astype(np.uint16)

cv2.imwrite(os.path.join(output_folder, "cross_section.tif"), cross_out)

astra.algorithm.delete(alg_id)
astra.data3d.delete(sino_id)
astra.data3d.delete(rec_id)

print("Reconstruction completed.")
print("Output directory:", output_folder)

elapsed = time.time() - t_start_all
print(f"Total elapsed time: {elapsed:.1f} s ({elapsed/60:.2f} min)")