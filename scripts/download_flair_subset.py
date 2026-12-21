import os, random, sqlite3, zipfile, subprocess

MTD_DIR = "/home/work2/datct/datasets/flair_hub_mtd/data/GLOBAL_ALL_MTD"
TMP_DIR = "/home/work2/datct/datasets/flair_hub"          # noi luu file .zip tam
OUT_DIR = "/home/work2/datct/datasets/flair_hub_subset"   # noi luu du lieu sach

DOMAINS = ["D006-2020", "D020-2019", "D004-2021", "D063-2019", "D083-2020", "D012-2019"]
MODS = ("AERIAL_RGBI", "DEM_ELEV", "AERIAL_LABEL-COSIA")
TOTAL_PX = 512 * 512
MIN_DTM_STD = 3.0
MIN_BLD_RATIO = 0.02
BG_KEEP_RATIO = 0.20
SEED = 42


def extract_patch_id(member: str, dom: str, mod: str):
    """
    Anh xa duong dan file trong .zip FLAIR-HUB ve dung patch_id trong metadata:
      Vi du: 'D020-2019_AERIAL_RGBI/AA-S1-9/D020-2019_AERIAL_RGBI_AA-S1-9_1-1.tif'
          -> 'D020-2019_AA-S1-9_1-1'
    """
    if member.endswith("/") or not member.lower().endswith(".tif"):
        return None
    parts = member.strip("/").split("/")
    stem = os.path.splitext(parts[-1])[0]

    # Cach 1: Bo _{mod}_ chen giua ten file (chuan FLAIR-HUB)
    token = f"_{mod}_"
    if token in stem:
        return stem.replace(token, "_", 1)

    # Cach 2 (du phong): Ghep {dom}_{zone_dir}_{row-col} neu ten file khac quy uoc modality
    if len(parts) >= 2 and "_" in stem:
        zone = parts[-2]
        rc = stem.rsplit("_", 1)[-1]
        if "-" in rc:
            return f"{dom}_{zone}_{rc}"

    if stem.startswith(f"{dom}_"):
        return stem
    return None


def count_existing_tifs(mod_out_dir: str) -> int:
    if not os.path.isdir(mod_out_dir):
        return 0
    count = 0
    for _, _, files in os.walk(mod_out_dir):
        for fn in files:
            if fn.lower().endswith(".tif"):
                count += 1
    return count


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # 1. Loc danh sach patch_id tu metadata
    print("[1/3] Dang loc metadata...")
    conn = sqlite3.connect(os.path.join(MTD_DIR, "GLOBAL_DEM_MTD_RADIO-STATS.gpkg"))
    cur = conn.cursor()
    cur.execute(
        f"ATTACH DATABASE '{os.path.join(MTD_DIR, 'GLOBAL_AERIAL_MTD_LABEL-COSIA.gpkg')}' AS cosia"
    )
    cur.execute(
        f"ATTACH DATABASE '{os.path.join(MTD_DIR, 'GLOBAL_ALL_MTD_SPLIT.gpkg')}' AS sp"
    )

    rows = cur.execute(
        '''
        SELECT d.patch_id, d.DTM_std, c."label-cosia_0", s.split_flairhub
        FROM "GLOBAL_DEM_MTD_RADIO-STATS" d
        JOIN cosia."GLOBAL_AERIAL_MTD_LABEL-COSIA" c ON d.patch_id = c.patch_id
        JOIN sp."GLOBAL_ALL_MTD_SPLIT" s ON d.patch_id = s.patch_id
        WHERE d.DTM_std IS NOT NULL
        '''
    ).fetchall()
    conn.close()

    pos_ids, bg_ids = [], []
    split_map = {}
    for pid, dtm, bld, sp in rows:
        dom = pid.split("_")[0]
        if dom not in DOMAINS or dtm < MIN_DTM_STD:
            continue
        r = (bld or 0) / TOTAL_PX
        split_map[pid] = sp
        if r >= MIN_BLD_RATIO:
            pos_ids.append(pid)
        elif r == 0:
            bg_ids.append(pid)

    random.seed(SEED)
    bg_sample = random.sample(bg_ids, int(len(bg_ids) * BG_KEEP_RATIO))
    keep_ids = set(pos_ids + bg_sample)

    for sp_name, fname in [
        ("train", "train_ids.txt"),
        ("valid", "val_ids.txt"),
        ("test", "test_ids.txt"),
    ]:
        ids = sorted([p for p in keep_ids if split_map[p] == sp_name])
        with open(os.path.join(OUT_DIR, fname), "w") as f:
            f.write("\n".join(ids) + "\n")
        print(f"  -> {fname}: {len(ids)} patches")

    print(
        f"  => TONG CONG: {len(keep_ids)} patches (Pos: {len(pos_ids)}, Hard BG: {len(bg_sample)})"
    )

    # 2. Tai cuon chieu & giai nen chon loc tung file .zip (tai -> giai nen -> kiem tra -> xoa zip)
    data_tmp_dir = os.path.join(TMP_DIR, "data")
    os.makedirs(data_tmp_dir, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN")

    for dom in DOMAINS:
        dom_keep = {p for p in keep_ids if p.startswith(dom + "_")}
        if not dom_keep:
            continue
        print(f"\n[2/3] Dang xu ly domain {dom} (can trich xuat {len(dom_keep)} patches/modality)...")

        for mod in MODS:
            mod_out_dir = os.path.join(OUT_DIR, f"{dom}_{mod}")
            existing = count_existing_tifs(mod_out_dir)
            if existing >= len(dom_keep):
                print(f"  [SKIP] {dom}_{mod}: da co san {existing}/{len(dom_keep)} file .tif trong {OUT_DIR}")
                continue

            fname = f"{dom}_{mod}.zip"
            url = f"https://huggingface.co/datasets/IGNF/FLAIR-HUB/resolve/main/data/{fname}"
            dst = os.path.join(data_tmp_dir, fname)

            print(f"  [DOWNLOAD] {fname} ...")
            cmd = ["wget", "-c", "-O", dst]
            if hf_token:
                cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
            cmd.append(url)
            subprocess.run(cmd, check=True)

            print(f"  [EXTRACT] {fname} ...")
            matched = 0
            extracted = 0
            sample_tifs = []
            with zipfile.ZipFile(dst, "r") as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".tif") and len(sample_tifs) < 5:
                        sample_tifs.append(member)
                    pid = extract_patch_id(member, dom, mod)
                    if pid and pid in dom_keep:
                        matched += 1
                        target_path = os.path.join(OUT_DIR, member)
                        if not os.path.exists(target_path):
                            zf.extract(member, OUT_DIR)
                            extracted += 1

            # Chot an toan: TUYET DOI KHONG xoa .zip neu khong khop file nao hoac thieu qua nhieu
            if matched == 0:
                raise RuntimeError(
                    f"[ABORT] Khong khop duoc patch nao trong {fname}! Giu nguyen file .zip tai {dst}.\n"
                    f"  Mau patch_id can tim: {sorted(dom_keep)[:3]}\n"
                    f"  Mau file trong zip  : {sample_tifs}"
                )

            if matched < int(0.95 * len(dom_keep)):
                print(
                    f"  [WARN] Chi khop {matched}/{len(dom_keep)} patches trong {fname} "
                    f"(moi giai nen {extracted}). Giu nguyen {dst} de kiem tra!"
                )
            else:
                os.remove(dst)
                print(
                    f"  [OK] {fname}: khop {matched}/{len(dom_keep)} (giai nen moi {extracted} file) "
                    f"-> da xoa file .zip tam."
                )

    print("\n[3/3] HOAN TAT! Du lieu sach nam tai:", OUT_DIR)


if __name__ == "__main__":
    main()
