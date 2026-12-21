import argparse
from collections import defaultdict
import os
import sqlite3

import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Thống kê top Domain và Patch gập ghềnh nhất có Building trong FLAIR-HUB."
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default="/home/work2/datct/datasets/flair_hub_mtd/data/GLOBAL_ALL_MTD",
        help="Thư mục GLOBAL_ALL_MTD chứa các file .gpkg",
    )
    args = parser.parse_args()

    base = args.base_dir
    conn = sqlite3.connect(os.path.join(base, "GLOBAL_DEM_MTD_RADIO-STATS.gpkg"))
    cur = conn.cursor()

    cur.execute(
        f"ATTACH DATABASE '{os.path.join(base, 'GLOBAL_AERIAL_MTD_LABEL-COSIA.gpkg')}' AS cosia"
    )
    cur.execute(
        f"ATTACH DATABASE '{os.path.join(base, 'GLOBAL_ALL_MTD_SPLIT.gpkg')}' AS sp"
    )

    query = '''
    SELECT 
        d.patch_id,
        d.DTM_std,
        d.DSM_std,
        c."label-cosia_0" AS bld_px,
        s.split_flairhub
    FROM "GLOBAL_DEM_MTD_RADIO-STATS" d
    JOIN cosia."GLOBAL_AERIAL_MTD_LABEL-COSIA" c ON d.patch_id = c.patch_id
    JOIN sp."GLOBAL_ALL_MTD_SPLIT" s ON d.patch_id = s.patch_id
    WHERE d.DTM_std IS NOT NULL
    '''

    dom_all = defaultdict(list)
    dom_bld = defaultdict(list)
    dom_split = {}
    top_patches = []

    total_px = 512 * 512  # 262,144

    for pid, dtm_std, dsm_std, bld_px, split in cur.execute(query):
        dom = pid.split("_")[0]
        dom_all[dom].append(dtm_std)
        dom_split[dom] = split
        bld_ratio = (bld_px or 0) / total_px
        if bld_ratio >= 0.05:  # >= 5% dien tich la Building
            dom_bld[dom].append(dtm_std)
        if bld_ratio >= 0.10:  # >= 10% dien tich la Building
            top_patches.append((dtm_std, dsm_std, bld_ratio * 100, split, pid))

    conn.close()

    # 1. Xep hang theo Domain (uu tien nhung domain co >= 50 patch chua nha)
    rows = []
    for dom, vals in dom_bld.items():
        if len(vals) >= 50:
            arr = np.array(vals)
            rows.append(
                (
                    arr.mean(),
                    np.percentile(arr, 90),
                    len(vals),
                    len(dom_all[dom]),
                    dom_split[dom],
                    dom,
                )
            )

    rows.sort(reverse=True)
    print("=== TOP 15 DOMAIN GAP GHENH NHAT (LOC PATCH CO >= 5% BUILDING) ===")
    print(
        f'{"Domain":<12} {"Split":<6} {"Mean_DTM_std":>12} {"P90_DTM_std":>12} '
        f'{"Bld_Patches":>12} {"Total_Patches":>14}'
    )
    for mean_s, p90_s, n_bld, n_all, sp_name, dom in rows[:15]:
        print(
            f"{dom:<12} {sp_name:<6} {mean_s:>12.2f} {p90_s:>12.2f} {n_bld:>12} {n_all:>14}"
        )

    # 2. Top 15 Patch rieng le
    top_patches.sort(reverse=True)
    print("\n=== TOP 15 PATCH GAP GHENH NHAT (>= 10% BUILDING) ===")
    print(
        f'{"Patch_ID":<28} {"Split":<6} {"DTM_std":>8} {"DSM_std":>8} {"Building%":>10}'
    )
    for dtm_s, dsm_s, b_pct, sp_name, pid in top_patches[:15]:
        print(f"{pid:<28} {sp_name:<6} {dtm_s:>8.2f} {dsm_s:>8.2f} {b_pct:>9.1f}%")


if __name__ == "__main__":
    main()
