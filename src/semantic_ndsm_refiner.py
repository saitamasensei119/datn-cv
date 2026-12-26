"""
Module cốt lõi cho thực nghiệm Hiệu chỉnh & Khôi phục `nDSM` Dẫn Đường Ngữ Nghĩa
(`Semantic-Guided nDSM Refinement`), triển khai đúng theo PLAN_SEMANTIC_GUIDED_NDSM_REFINEMENT.md:

  - M0  : Baseline `Pred nDSM` gốc từ DSM2DTM: max(DSM - pred_dtm, 0)
  - M1a : Semantic Ground-Residual Global Median Bias Correction (bền vững tối đa)
  - M1b : Semantic Ground-Residual Smooth Local Field Correction (xử lý lệch theo vùng/dốc)
  - M2  : Semantic Ground-Anchored Harmonic (Laplace) DTM Reconstruction (tái tạo mặt đất trần từ DSM[Ground])
  - M3  : Ground-Consistency Adaptive Hybrid (`M1b` + `M2` theo `sigma_MAD` trên vùng Ground, không cần GT!)

Tích hợp đầy đủ 3 lớp bảo vệ chống rủi ro `False Ground` (mái nhà/cây cao bị phân đoạn nhầm là mặt đất):
  1. Chọn tập lớp `Ground` bảo thủ (bỏ Building, Tree, Clutter, Vineyard).
  2. Co biên an toàn (`Safety Erosion`) loại bỏ mép tường nhà và tán cây.
  3. Lọc ngoại lai cao độ cục bộ theo nền mặt đất mượt (bất biến với sườn núi dốc tuyến tính) + fallback mật độ Ground.
"""

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from scipy import ndimage as ndi
except ImportError as exc:
    raise ImportError("Cần cài đặt `scipy` cho module semantic_ndsm_refiner.") from exc


def binary_erode_square(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    """Co hình thái học hình vuông (2r+1)x(2r+1) độ phức tạp O(r) bằng NumPy thuần."""
    if radius <= 0:
        return mask_bool.copy()
    h, w = mask_bool.shape
    k = 2 * radius + 1
    pad = np.pad(mask_bool, ((radius, radius), (radius, radius)), mode="edge")
    vert = np.ones((h, w + 2 * radius), dtype=bool)
    for dy in range(k):
        vert &= pad[dy : dy + h, :]
    out = np.ones((h, w), dtype=bool)
    for dx in range(k):
        out &= vert[:, dx : dx + w]
    return out


def _downsample_block_stats(
    arr: np.ndarray,
    mask: np.ndarray,
    factor: int,
    stat: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hạ mẫu (H, W) -> (H//f, W//f) chỉ tính trên các pixel `mask == True`.
    Dùng `mean` (cực nhanh) hoặc `p25` (chống outlier dương).
    """
    h, w = arr.shape
    if factor <= 1:
        return arr.astype(np.float32, copy=True), mask.astype(bool, copy=True)

    nh = (h + factor - 1) // factor
    nw = (w + factor - 1) // factor
    pad_h = nh * factor - h
    pad_w = nw * factor - w

    a_pad = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else arr
    m_pad = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False) if (pad_h or pad_w) else mask

    a_blk = a_pad.reshape(nh, factor, nw, factor).transpose(0, 2, 1, 3).reshape(nh, nw, factor * factor)
    m_blk = m_pad.reshape(nh, factor, nw, factor).transpose(0, 2, 1, 3).reshape(nh, nw, factor * factor)

    cnt = m_blk.sum(axis=-1)
    valid_cell = cnt > 0
    out = np.zeros((nh, nw), dtype=np.float32)
    if not np.any(valid_cell):
        return out, valid_cell

    if stat == "p25":
        # Vectorized C sort (+inf thay cho non-ground) nhanh hơn np.nanpercentile 50-100x trên 6000x6000
        tmp = np.where(m_blk[valid_cell], a_blk[valid_cell], np.inf)
        tmp.sort(axis=-1)
        idx = (cnt[valid_cell] - 1) // 4
        vals = np.take_along_axis(tmp, idx[:, None], axis=-1)[:, 0]
        out[valid_cell] = vals.astype(np.float32)
    else:
        s = np.where(m_blk, a_blk, 0.0).sum(axis=-1, dtype=np.float64)
        out[valid_cell] = (s[valid_cell] / cnt[valid_cell]).astype(np.float32)
    return out, valid_cell


def _upsample_bilinear(arr_small: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Nội suy song tuyến tính (bilinear) chuẩn xác về kích thước (target_h, target_w)."""
    sh, sw = arr_small.shape
    if sh == target_h and sw == target_w:
        return arr_small.astype(np.float32, copy=False)
    # Dùng scipy.ndimage.zoom order=1 (bilinear, mode='nearest' giữ biên không bị tối)
    out = ndi.zoom(arr_small.astype(np.float32), zoom=(target_h / sh, target_w / sw), order=1, mode="nearest")
    return out[:target_h, :target_w].astype(np.float32)


def _solve_harmonic_multigrid(
    values: np.ndarray,
    known_mask: np.ndarray,
    iters_per_level: int = 50,
    min_side: int = 16,
) -> np.ndarray:
    """
    Giải phương trình điều hòa Laplace (∇²u = 0) trên miền lỗ khuyết (~known_mask)
    bằng lược đồ đa lưới (Coarse-to-Fine Multigrid Jacobi Relaxation).

    Ưu điểm vật lý:
      - Nghiệm của ∇²u = 0 trên mặt phẳng nghiêng z = ax + by + c là CHÍNH XÁC tuyệt đối (0 sai số bậc thang),
        cực kỳ phù hợp cho địa hình núi dốc FLAIR-HUB lẫn đô thị phẳng Potsdam.
      - Hội tụ nhanh O(N) nhờ khởi tạo từ lưới thô lên lưới mịn.
    """
    h, w = values.shape
    if np.all(known_mask):
        return values.astype(np.float32, copy=True)
    if not np.any(known_mask):
        return np.zeros((h, w), dtype=np.float32)

    # Xây kim tự tháp từ lưới mịn xuống lưới thô
    pyramid: List[Tuple[np.ndarray, np.ndarray]] = [(values.astype(np.float32), known_mask.astype(bool))]
    cur_v, cur_m = pyramid[0]
    while min(cur_v.shape) > min_side:
        cur_v, cur_m = _downsample_block_stats(cur_v, cur_m, factor=2, stat="mean")
        pyramid.append((cur_v, cur_m))

    # Khởi tạo ở tầng thô nhất bằng Nearest-Neighbor (EDT)
    coarsest_v, coarsest_m = pyramid[-1]
    if np.any(coarsest_m):
        _, idx = ndi.distance_transform_edt(~coarsest_m, return_indices=True)
        u = coarsest_v[tuple(idx)].astype(np.float32)
    else:
        u = np.zeros_like(coarsest_v, dtype=np.float32)

    # Đi ngược từ thô -> mịn, tại mỗi tầng làm mượt Laplace giữ cứng biên known_mask
    for level_idx in range(len(pyramid) - 1, -1, -1):
        lv_v, lv_m = pyramid[level_idx]
        lh, lw = lv_v.shape
        if u.shape != (lh, lw):
            u = _upsample_bilinear(u, lh, lw)
        u[lv_m] = lv_v[lv_m]

        unknown = ~lv_m
        if not np.any(unknown):
            continue

        # Nhiều bước hơn ở tầng thô (rẻ), vừa đủ ở tầng mịn
        n_iter = iters_per_level if level_idx == 0 else max(iters_per_level, 80)
        for _ in range(n_iter):
            # 4-neighbor average với biên replicate (Neumann ∂u/∂n = 0)
            up = np.empty_like(u)
            up[0, :] = u[0, :]
            up[1:, :] = u[:-1, :]

            dn = np.empty_like(u)
            dn[-1, :] = u[-1, :]
            dn[:-1, :] = u[1:, :]

            lt = np.empty_like(u)
            lt[:, 0] = u[:, 0]
            lt[:, 1:] = u[:, :-1]

            rt = np.empty_like(u)
            rt[:, -1] = u[:, -1]
            rt[:, :-1] = u[:, 1:]

            u_new = 0.25 * (up + dn + lt + rt)
            u[unknown] = u_new[unknown]

    return u


def build_safe_ground_mask(
    pred_mask: np.ndarray,
    ground_class_ids: Iterable[int],
    erode_radius: int = 2,
    dsm: Optional[np.ndarray] = None,
    gsd_m: float = 0.20,
    reject_outliers: bool = True,
    outlier_sigma_m: float = 8.0,
    outlier_thresh_m: float = 2.5,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Xây dựng 2 mặt nạ Ground từ nhãn phân đoạn:
      1. `safe_ground`: đã chọn tập lớp Ground bảo thủ + co biên `erode_radius` (dùng cho M1).
      2. `clean_ground`: đã lọc thêm ngoại lai cao độ cục bộ so với mặt đất mượt xung quanh (dùng cho M2),
         bất biến với độ dốc tuyến tính của sườn núi nhưng chặn triệt để mái nhà/cây cao bị nhận nhầm là Ground.
    """
    ground_ids_list = list(ground_class_ids)
    raw_ground = np.isin(pred_mask, ground_ids_list)
    if valid_mask is not None:
        raw_ground &= valid_mask

    safe_ground = binary_erode_square(raw_ground, radius=erode_radius)
    if valid_mask is not None:
        safe_ground &= valid_mask

    if not reject_outliers or dsm is None or not np.any(safe_ground):
        return safe_ground, safe_ground.copy()

    # Tính nền mặt đất mượt trên lưới hạ mẫu nhẹ (~0.4 m/px) để cực nhanh trên cả 6000x6000 và 512x512
    h, w = dsm.shape
    ds_factor = max(1, int(round(0.40 / max(gsd_m, 1e-3))))
    if ds_factor > 8:
        ds_factor = 8
    sigma_px_small = max(2.0, outlier_sigma_m / (gsd_m * ds_factor))

    clean_ground = safe_ground.copy()
    for _ in range(2):
        if not np.any(clean_ground):
            break
        d_s, m_s = _downsample_block_stats(dsm, clean_ground, factor=ds_factor, stat="mean")
        w_f = m_s.astype(np.float32)
        num = ndi.gaussian_filter(d_s * w_f, sigma=sigma_px_small, mode="nearest")
        den = ndi.gaussian_filter(w_f, sigma=sigma_px_small, mode="nearest")
        bg_small = np.where(den > 1e-4, num / np.maximum(den, 1e-4), d_s)
        bg_full = _upsample_bilinear(bg_small, h, w)

        # Chỉ loại điểm nhô CAO bất thường (> +outlier_thresh_m) so với mặt đất mượt xung quanh
        # (giữ nguyên mặt đất phẳng/dốc mượt vì dsm - bg ≈ 0 trên mặt phẳng nghiêng!)
        is_elevated_outlier = (dsm - bg_full) > outlier_thresh_m
        clean_ground &= ~is_elevated_outlier

    return safe_ground, clean_ground


def refine_ndsm_all_methods(
    dsm: np.ndarray,
    pred_dtm: np.ndarray,
    pred_mask: np.ndarray,
    ground_class_ids: Iterable[int],
    gsd_m: float,
    erode_radius: int,
    m1b_grid_px: int,
    m2_work_downsample: int,
    tau_sigma_m: float = 1.0,
    min_ground_frac: float = 0.05,
    outlier_thresh_m: float = 2.5,
    valid_mask: Optional[np.ndarray] = None,
    precomputed_grounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Chạy đồng thời M0, M1a, M1b, M2, M3 trên 1 bình đồ (Potsdam) hoặc 1 mảnh (FLAIR-HUB).

    Trả về:
      - `ndsms`: dict ánh xạ tên phương pháp -> mảng float32 (H, W) đã clip >= 0.0
      - `diag` : dict thông số chẩn đoán (`ground_frac`, `r_med_m`, `sigma_mad_m`, `alpha_m3`, ...)
    """
    h, w = dsm.shape
    dsm_f = dsm.astype(np.float32, copy=False)
    dtm0 = pred_dtm.astype(np.float32, copy=False)

    # M0: Baseline DSM2DTM gốc
    ndsm_m0 = np.maximum(dsm_f - dtm0, 0.0).astype(np.float32)

    if precomputed_grounds is not None:
        safe_g, clean_g = precomputed_grounds
    else:
        safe_g, clean_g = build_safe_ground_mask(
            pred_mask=pred_mask,
            ground_class_ids=ground_class_ids,
            erode_radius=erode_radius,
            dsm=dsm_f,
            gsd_m=gsd_m,
            reject_outliers=True,
            outlier_sigma_m=8.0,
            outlier_thresh_m=outlier_thresh_m,
            valid_mask=valid_mask,
        )

    total_px = float(np.count_nonzero(valid_mask)) if valid_mask is not None else float(h * w)
    safe_cnt = int(np.count_nonzero(safe_g))
    clean_cnt = int(np.count_nonzero(clean_g))
    safe_frac = safe_cnt / max(total_px, 1.0)
    clean_frac = clean_cnt / max(total_px, 1.0)

    # Fallback an toàn nếu vùng Ground quá ít (< min_ground_frac)
    if safe_frac < min_ground_frac or safe_cnt < 50:
        ndsms = {
            "M0": ndsm_m0,
            "M1a": ndsm_m0.copy(),
            "M1b": ndsm_m0.copy(),
            "M2": ndsm_m0.copy(),
            "M3": ndsm_m0.copy(),
        }
        diag = {
            "safe_ground_frac": round(safe_frac, 4),
            "clean_ground_frac": round(clean_frac, 4),
            "r_med_m": 0.0,
            "sigma_mad_m": 0.0,
            "alpha_m3": 1.0,
            "fallback_triggered": 1.0,
        }
        return ndsms, diag

    # --- M1a: Global Median Bias Correction ---
    res_g = (dsm_f[safe_g] - dtm0[safe_g]).astype(np.float64)
    r_med = float(np.median(res_g))
    mad = float(np.median(np.abs(res_g - r_med)))
    sigma_mad = float(1.4826 * mad)

    dtm_m1a = dtm0 + np.float32(r_med)
    ndsm_m1a = np.maximum(dsm_f - dtm_m1a, 0.0).astype(np.float32)

    # --- M1b: Spatially-Varying Smooth Residual Field ---
    gh = max(2, (h + m1b_grid_px - 1) // m1b_grid_px)
    gw = max(2, (w + m1b_grid_px - 1) // m1b_grid_px)
    r_grid = np.zeros((gh, gw), dtype=np.float32)
    r_known = np.zeros((gh, gw), dtype=bool)
    min_cell_px = max(20, int(0.03 * m1b_grid_px * m1b_grid_px))
    # Ngưỡng cắt ngoại lai quanh r_med để 1 ô nhiều False Ground không kéo nổ
    iqr_clip = max(3.0 * sigma_mad, 2.0)

    res_full = dsm_f - dtm0
    for gy in range(gh):
        y0 = gy * m1b_grid_px
        y1 = min(h, y0 + m1b_grid_px)
        for gx in range(gw):
            x0 = gx * m1b_grid_px
            x1 = min(w, x0 + m1b_grid_px)
            sub_m = safe_g[y0:y1, x0:x1]
            if int(np.count_nonzero(sub_m)) < min_cell_px:
                continue
            vals = res_full[y0:y1, x0:x1][sub_m]
            c_med = float(np.median(vals))
            c_med = float(np.clip(c_med, r_med - iqr_clip, r_med + iqr_clip))
            r_grid[gy, gx] = c_med
            r_known[gy, gx] = True

    if np.any(r_known):
        r_grid_filled = _solve_harmonic_multigrid(r_grid, r_known, iters_per_level=60, min_side=4)
        r_grid_smooth = ndi.gaussian_filter(r_grid_filled, sigma=0.8, mode="nearest")
        r_field = _upsample_bilinear(r_grid_smooth, h, w)
    else:
        r_field = np.full((h, w), r_med, dtype=np.float32)

    dtm_m1b = dtm0 + r_field
    ndsm_m1b = np.maximum(dsm_f - dtm_m1b, 0.0).astype(np.float32)

    # --- M2: Semantic Ground-Anchored Harmonic DTM Reconstruction ---
    if clean_frac < min_ground_frac or clean_cnt < 50:
        dtm_m2 = dtm_m1b.copy()
    else:
        # Dùng p25 khi hạ mẫu để chống sót pixel mái nhà lọt vào ô Ground
        d_work, m_work = _downsample_block_stats(dsm_f, clean_g, factor=m2_work_downsample, stat="p25")
        dtm_work = _solve_harmonic_multigrid(d_work, m_work, iters_per_level=60, min_side=16)
        dtm_work = ndi.gaussian_filter(dtm_work, sigma=0.75, mode="nearest")
        dtm_m2 = _upsample_bilinear(dtm_work, h, w)
        # Trên các pixel Ground sạch đã xác nhận, blend giữ sát DSM thật
        dtm_m2 = np.where(clean_g, dsm_f, dtm_m2)

    ndsm_m2 = np.maximum(dsm_f - dtm_m2, 0.0).astype(np.float32)

    # --- M3: Ground-Consistency Adaptive Hybrid (Không cần GT!) ---
    alpha = float(np.exp(-(sigma_mad ** 2) / (2.0 * max(tau_sigma_m, 1e-3) ** 2)))
    dtm_m3 = (alpha * dtm_m1b + (1.0 - alpha) * dtm_m2).astype(np.float32)
    ndsm_m3 = np.maximum(dsm_f - dtm_m3, 0.0).astype(np.float32)

    ndsms = {
        "M0": ndsm_m0,
        "M1a": ndsm_m1a,
        "M1b": ndsm_m1b,
        "M2": ndsm_m2,
        "M3": ndsm_m3,
    }
    diag = {
        "safe_ground_frac": round(safe_frac, 4),
        "clean_ground_frac": round(clean_frac, 4),
        "r_med_m": round(r_med, 4),
        "sigma_mad_m": round(sigma_mad, 4),
        "alpha_m3": round(alpha, 4),
        "fallback_triggered": 0.0,
    }
    return ndsms, diag


def audit_false_ground_rate(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    ground_class_ids: Iterable[int],
    erode_radius: int,
    dsm: np.ndarray,
    gsd_m: float,
    outlier_thresh_m: float = 2.5,
    ignore_index: int = 255,
    precomputed_grounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, float]:
    """Đo tỷ lệ `False Ground` (%) trước và sau 3 lớp lọc bảo vệ để kiểm toán rủi ro phân đoạn sai."""
    valid = gt_mask != ignore_index
    g_ids = list(ground_class_ids)
    gt_is_ground = np.isin(gt_mask, g_ids) & valid
    raw_pred_g = np.isin(pred_mask, g_ids) & valid

    if precomputed_grounds is not None:
        safe_g = precomputed_grounds[0] & valid
        clean_g = precomputed_grounds[1] & valid
    else:
        safe_g, clean_g = build_safe_ground_mask(
            pred_mask=pred_mask,
            ground_class_ids=g_ids,
            erode_radius=erode_radius,
            dsm=dsm,
            gsd_m=gsd_m,
            reject_outliers=True,
            outlier_sigma_m=8.0,
            outlier_thresh_m=outlier_thresh_m,
            valid_mask=None,
        )
        safe_g = safe_g & valid
        clean_g = clean_g & valid

    def _fg_pct(m: np.ndarray) -> float:
        tot = int(np.count_nonzero(m))
        if tot == 0:
            return 0.0
        bad = int(np.count_nonzero(m & (~gt_is_ground)))
        return round(bad / tot * 100.0, 2)

    return {
        "raw_false_ground_pct": _fg_pct(raw_pred_g),
        "safe_false_ground_pct": _fg_pct(safe_g),
        "clean_false_ground_pct": _fg_pct(clean_g),
    }


def compute_ndsm_and_volume_unit_stats(
    pred_ndsm: np.ndarray,
    gt_ndsm: np.ndarray,
    pred_bld: np.ndarray,
    gt_bld: np.ndarray,
    gt_ground: np.ndarray,
    valid: np.ndarray,
    pixel_area: float,
) -> dict:
    """
    Tính thống kê tích lũy (sufficient statistics) cho 1 bình đồ / mảnh:
      - Chất lượng nDSM thượng nguồn: All-pixel, Building-pixel, Ground-pixel
      - Thể tích 3D hạ nguồn End-to-End (dùng `pred_bld × pred_ndsm` so với `gt_bld × gt_ndsm`).
    """
    p = pred_ndsm.astype(np.float64, copy=False)
    g = gt_ndsm.astype(np.float64, copy=False)

    # 1. All-pixel nDSM
    pv = p[valid]
    gv = g[valid]
    err = pv - gv
    abs_err = np.abs(err)

    # 2. GT Building-pixel nDSM (quyết định trực tiếp chiều cao mái nhà)
    bm = gt_bld & valid
    pb = p[bm]
    gb = g[bm]
    eb = pb - gb

    # 3. GT Ground-pixel nDSM
    gm = gt_ground & valid
    pg = p[gm]
    gg = g[gm]
    eg = np.abs(pg - gg)

    # 4. Downstream 3D Building Volume (End-to-End: pred_bld × pred_ndsm vs gt_bld × gt_ndsm)
    g_b = gt_bld & valid
    p_b = pred_bld & valid
    tp = g_b & p_b
    fp = (~g_b) & p_b
    fn = g_b & (~p_b)

    v_gt = float(np.sum(g[g_b]) * pixel_area)
    v_pred = float(np.sum(p[p_b]) * pixel_area)
    v_fp = float(np.sum(p[fp]) * pixel_area)
    v_fn = float(np.sum(g[fn]) * pixel_area)
    v_h_tp_abs = float(np.sum(np.abs(p[tp] - g[tp])) * pixel_area)
    e_abs = v_fp + v_fn + v_h_tp_abs

    return {
        "all_n": int(pv.size),
        "all_sum_abs": float(abs_err.sum()),
        "all_sum_sq": float((err * err).sum()),
        "all_sum_err": float(err.sum()),
        "all_sum_p": float(pv.sum()),
        "all_sum_g": float(gv.sum()),
        "all_sum_pp": float((pv * pv).sum()),
        "all_sum_gg": float((gv * gv).sum()),
        "all_sum_pg": float((pv * gv).sum()),
        "bld_n": int(pb.size),
        "bld_sum_abs": float(np.abs(eb).sum()),
        "bld_sum_sq": float((eb * eb).sum()),
        "bld_sum_err": float(eb.sum()),
        "bld_mae_unit": float(np.mean(np.abs(eb))) if pb.size > 0 else float("nan"),
        "gnd_n": int(pg.size),
        "gnd_sum_abs": float(eg.sum()),
        "gnd_gt1m": int(np.count_nonzero(pg > 1.0)),
        "v_gt_m3": v_gt,
        "v_pred_m3": v_pred,
        "e_abs_m3": e_abs,
        "v_h_tp_abs_m3": v_h_tp_abs,
    }


def aggregate_unit_stats(
    meta: dict,
    unit_records: List[dict],
    m0_unit_records: Optional[List[dict]] = None,
    min_vol_for_mape: float = 100.0,
) -> dict:
    """Tổng hợp chỉ số toàn tập (All-pixel, Building-pixel, Ground-pixel, Volume End-to-End, Win-rate)."""
    def _s(k: str) -> float:
        return float(sum(r[k] for r in unit_records))

    n_all = max(int(_s("all_n")), 1)
    all_mae = _s("all_sum_abs") / n_all
    all_rmse = float(np.sqrt(_s("all_sum_sq") / n_all))
    all_bias = _s("all_sum_err") / n_all

    mp = _s("all_sum_p") / n_all
    mg = _s("all_sum_g") / n_all
    cov = (_s("all_sum_pg") / n_all) - mp * mg
    vp = max((_s("all_sum_pp") / n_all) - mp * mp, 1e-12)
    vg = max((_s("all_sum_gg") / n_all) - mg * mg, 1e-12)
    pearson_r = float(cov / np.sqrt(vp * vg))

    n_bld = max(int(_s("bld_n")), 1)
    bld_mae = _s("bld_sum_abs") / n_bld
    bld_rmse = float(np.sqrt(_s("bld_sum_sq") / n_bld))
    bld_bias = _s("bld_sum_err") / n_bld

    n_gnd = max(int(_s("gnd_n")), 1)
    gnd_mae = _s("gnd_sum_abs") / n_gnd
    gnd_gt1m_pct = _s("gnd_gt1m") / n_gnd * 100.0

    v_gt_arr = np.array([r["v_gt_m3"] for r in unit_records], dtype=np.float64)
    v_pr_arr = np.array([r["v_pred_m3"] for r in unit_records], dtype=np.float64)
    tot_gt = float(v_gt_arr.sum())
    tot_pr = float(v_pr_arr.sum())
    tot_e_abs = _s("e_abs_m3")
    tot_h_tp = _s("v_h_tp_abs_m3")

    nz = v_gt_arr >= min_vol_for_mape
    unit_mape = float(np.mean(np.abs(v_pr_arr[nz] - v_gt_arr[nz]) / v_gt_arr[nz] * 100.0)) if np.any(nz) else 0.0
    ss_res = float(np.sum((v_gt_arr - v_pr_arr) ** 2))
    ss_tot = float(np.sum((v_gt_arr - np.mean(v_gt_arr)) ** 2))
    vol_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12)) if v_gt_arr.size >= 2 else float("nan")

    # Tỷ lệ Win-rate (số bình đồ/mảnh có Bld-MAE tốt hơn M0)
    win_rate = None
    if m0_unit_records is not None and len(m0_unit_records) == len(unit_records):
        valid_pairs = [
            (r["bld_mae_unit"], r0["bld_mae_unit"])
            for r, r0 in zip(unit_records, m0_unit_records)
            if np.isfinite(r["bld_mae_unit"]) and np.isfinite(r0["bld_mae_unit"])
        ]
        if valid_pairs:
            wins = sum(1 for a, b in valid_pairs if a < b - 1e-6)
            win_rate = round(wins / len(valid_pairs) * 100.0, 1)

    return {
        **meta,
        "all_mae_m": round(all_mae, 4),
        "all_rmse_m": round(all_rmse, 4),
        "all_bias_m": round(all_bias, 4),
        "pearson_r": round(pearson_r, 4),
        "bld_mae_m": round(bld_mae, 4),
        "bld_rmse_m": round(bld_rmse, 4),
        "bld_bias_m": round(bld_bias, 4),
        "gnd_mae_m": round(gnd_mae, 4),
        "gnd_gt1m_pct": round(gnd_gt1m_pct, 2),
        "vol_global_rve_pct": round(abs(tot_pr - tot_gt) / max(tot_gt, 1e-6) * 100.0, 2),
        "vol_global_bias_pct": round((tot_pr - tot_gt) / max(tot_gt, 1e-6) * 100.0, 2),
        "vol_unit_mape_pct": round(unit_mape, 2),
        "vol_r2": round(vol_r2, 4),
        "vol_e_abs_pct": round(tot_e_abs / max(tot_gt, 1e-6) * 100.0, 2),
        "vol_share_h_tp_pct": round(tot_h_tp / max(tot_e_abs, 1e-9) * 100.0, 1),
        "bld_mae_win_rate_pct": win_rate,
    }
