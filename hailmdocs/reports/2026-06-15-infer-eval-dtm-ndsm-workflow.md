> **Frozen record — not maintained.**  
> Recorded 2026-06-15. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# Infer/Eval DTM va nDSM - workflow va ket qua

File nay tom tat cac viec da lam voi experiment:

`experiments/potsdam_dtm_pixel_loss_20k`

Muc tieu la lap lai duoc infer/eval cho dataset moi voi 3 kieu danh gia:

- DTM: so sanh `pred_dtm.tif` voi ground truth DTM.
- nDSM unclipped: tinh `pred_ndsm = DSM - pred_dtm`, khong clip gia tri am.
- nDSM clipped: tinh `pred_ndsm = max(DSM - pred_dtm, 0)`.

## Nguyen tac chinh

1. Model experiment nay la DTM model, config frozen co `data.dtm_dir: dtm`, nen infer mac dinh sinh `pred_dtm.tif`.
2. Khi can danh gia nDSM tu DTM prediction, khong infer lai model. Tinh nDSM tu:

   ```text
   pred_ndsm = DSM - pred_dtm
   ```

3. `tools/compute_ndsm_from_dtm.py` mac dinh clip gia tri am ve 0. Neu muon khong clip, dung `--no_clip`.
4. `tools/evaluate.py` khi dung `--from_experiment` se doc frozen config. Voi full raster ngoai patch split, can override:

   ```bash
   --set data.split_json=""
   ```

   Neu khong, evaluate co the lay `split_dataset_dtm.json` cua patch set va match sai/khong match duoc full raster.

5. De chay tren GPU theo yeu cau, dung:

   ```bash
   CUDA_VISIBLE_DEVICES=1
   ```

   Trong moi truong da kiem tra, `CUDA_VISIBLE_DEVICES=1 python -c ...` lam PyTorch chi thay `NVIDIA GeForce RTX 5070 Ti` la `cuda:0`. Khong nen dua vao `--set device=cuda:1` voi `tools/infer_eval.py`, vi tool nay khong apply `--set` trong nhanh `--from_experiment`.

## Ket qua hien co

| Dataset | Target / variant | Images | Valid pixels | MAE (m) | RMSE (m) | Mean error (m) | P95 abs (m) | P99 abs (m) | Ket qua |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Potsdam full raster test | DTM | 14 | 503,994,000 | 0.633873 | 1.405017 | +0.608077 | 1.715000 | 5.235000 | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1/evaluation/results_summary.txt` |
| Potsdam full raster test | nDSM, clipped/legacy `pred_ndsm.tif` | 14 | not reported in old summary | 0.422570 | 1.148325 | -0.396102 | 1.629557 | 5.025332 | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_ndsm_full_metrics/results_summary.txt` |
| Kho xang | DTM | 1 | 6,110,151 | 0.459462 | 0.624099 | +0.217999 | 1.005000 | 1.815000 | `experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_dtm/evaluation/results_summary.txt` |
| Kho xang | nDSM, unclipped | 1 | 6,110,151 | 0.459462 | 0.624099 | -0.217999 | 1.005000 | 1.815000 | `experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_unclipped/evaluation/results_summary.txt` |
| Kho xang | nDSM, clipped to 0 | 1 | 6,110,151 | 0.395518 | 0.592212 | -0.119079 | 0.995000 | 1.825000 | `experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_clipped/evaluation/results_summary.txt` |
| Des Moines | nDSM, existing old result | 1 | 225,000,000 | 2.151025 | 3.663989 | +2.072729 | 8.207012 | 13.619617 | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_full_metrics/results_summary.txt` |

Ghi chu ve Des Moines: trong experiment `potsdam_dtm_pixel_loss_20k` hien chi thay summary nDSM cu, khong thay inference output `pred_dtm.tif`/`pred_ndsm.tif` di kem. Dataset co san:

- DSM: `datasets/des_moines_city/dsm/des_moines.tif`
- DTM: `datasets/des_moines_city/dtm/des_moines.tif`
- nDSM: `datasets/des_moines_city/ndsm/des_moines.tif`

Can chay lai infer DTM neu muon co day du DTM, nDSM unclipped va nDSM clipped cho Des Moines trong cung experiment nay.

## Nhung gi da lam

### Kho xang

Input:

- DSM: `kho_xang_infer_eval/Khoxang_H6_DSM_resample_03m.tif`
- nDSM GT: `kho_xang_infer_eval/ndsm_output.tif`

Vi khong co file DTM GT truc tiep, da tao DTM GT bang:

```text
dtm_gt = DSM - nDSM_GT
```

File tao ra:

`kho_xang_infer_eval/dtm_gt_from_dsm_minus_ndsm.tif`

Lenh da dung de tao DTM GT:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import rasterio

root = Path('kho_xang_infer_eval')
dsm_path = root / 'Khoxang_H6_DSM_resample_03m.tif'
ndsm_path = root / 'ndsm_output.tif'
dtm_path = root / 'dtm_gt_from_dsm_minus_ndsm.tif'

with rasterio.open(dsm_path) as dsm_src, rasterio.open(ndsm_path) as ndsm_src:
    dsm = dsm_src.read(1).astype('float32')
    ndsm = ndsm_src.read(1).astype('float32')
    profile = dsm_src.profile.copy()
    dsm_nodata = dsm_src.nodata
    ndsm_nodata = ndsm_src.nodata

valid = np.isfinite(dsm) & np.isfinite(ndsm)
if dsm_nodata is not None:
    valid &= dsm != dsm_nodata
if ndsm_nodata is not None:
    valid &= ndsm != ndsm_nodata

nodata = -10000.0
dtm = np.full(dsm.shape, nodata, dtype='float32')
dtm[valid] = dsm[valid] - ndsm[valid]

profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')
with rasterio.open(dtm_path, 'w', **profile) as dst:
    dst.write(dtm, 1)
PY
```

Infer + eval DTM:

```bash
CUDA_VISIBLE_DEVICES=1 MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/infer_eval.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --input kho_xang_infer_eval/Khoxang_H6_DSM_resample_03m.tif \
  --gt_file kho_xang_infer_eval/dtm_gt_from_dsm_minus_ndsm.tif \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_dtm \
  --tiling
```

Tao nDSM prediction khong clip:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import rasterio

root = Path('.')
dsm_path = root / 'kho_xang_infer_eval/Khoxang_H6_DSM_resample_03m.tif'
pred_dtm_path = root / 'experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_dtm/inference/Khoxang_H6_DSM_resample_03m/pred_dtm.tif'
out_dir = root / 'experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_unclipped/inference/Khoxang_H6_DSM_resample_03m'
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / 'pred_ndsm.tif'

with rasterio.open(dsm_path) as dsm_src, rasterio.open(pred_dtm_path) as dtm_src:
    dsm = dsm_src.read(1).astype('float32')
    pred_dtm = dtm_src.read(1).astype('float32')
    profile = dsm_src.profile.copy()
    dsm_nodata = dsm_src.nodata
    dtm_nodata = dtm_src.nodata

valid = np.isfinite(dsm) & np.isfinite(pred_dtm)
if dsm_nodata is not None:
    valid &= dsm != dsm_nodata
if dtm_nodata is not None:
    valid &= pred_dtm != dtm_nodata

nodata = -10000.0
pred_ndsm = np.full(dsm.shape, nodata, dtype='float32')
pred_ndsm[valid] = dsm[valid] - pred_dtm[valid]

profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')
with rasterio.open(out_path, 'w', **profile) as dst:
    dst.write(pred_ndsm, 1)
PY
```

Evaluate nDSM unclipped:

```bash
MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_unclipped/inference \
  --gt_file kho_xang_infer_eval/ndsm_output.tif \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_unclipped/evaluation \
  --set data.dtm_dir=ndsm data.split_json=""
```

Tao nDSM prediction clipped:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import rasterio

in_path = Path('experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_unclipped/inference/Khoxang_H6_DSM_resample_03m/pred_ndsm.tif')
out_dir = Path('experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_clipped/inference/Khoxang_H6_DSM_resample_03m')
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / 'pred_ndsm.tif'

with rasterio.open(in_path) as src:
    arr = src.read(1).astype('float32')
    profile = src.profile.copy()
    nodata = src.nodata

valid = np.isfinite(arr)
if nodata is not None:
    valid &= arr != nodata

clipped = arr.copy()
clipped[valid] = np.maximum(clipped[valid], 0.0)

profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')
with rasterio.open(out_path, 'w', **profile) as dst:
    dst.write(clipped, 1)
PY
```

Evaluate nDSM clipped:

```bash
MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_clipped/inference \
  --gt_file kho_xang_infer_eval/ndsm_output.tif \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval_ndsm_clipped/evaluation \
  --set data.dtm_dir=ndsm data.split_json=""
```

### Potsdam full raster test

Input:

- DSM dir: `datasets/potsdam_dataset/potsdam/rasters/test/dsm`
- nDSM GT dir: `datasets/potsdam_dataset/potsdam/rasters/test/ndsm`
- DTM GT dir da tao: `datasets/potsdam_dataset/potsdam/rasters/test/dtm_full_from_dsm_minus_ndsm`

Repo chi co mot full-raster DTM truc tiep trong `rasters/test`, nhung patch DTM cua repo duoc tao theo logic `DTM = DSM - nDSM`. De danh gia 14 full raster tren DTM, da tao 14 DTM GT full raster bang cung logic do.

Tao DTM GT cho 14 raster:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import rasterio

root = Path('datasets/potsdam_dataset/potsdam/rasters/test')
dsm_dir = root / 'dsm'
ndsm_dir = root / 'ndsm'
out_dir = root / 'dtm_full_from_dsm_minus_ndsm'
out_dir.mkdir(parents=True, exist_ok=True)

for dsm_path in sorted(dsm_dir.glob('dsm_potsdam_*.tif')):
    suffix = dsm_path.name.replace('dsm_', '')
    ndsm_path = ndsm_dir / ('ndsm_' + suffix)
    out_path = out_dir / ('dtm_' + suffix)

    with rasterio.open(dsm_path) as dsm_src, rasterio.open(ndsm_path) as ndsm_src:
        dsm = dsm_src.read(1).astype('float32')
        ndsm = ndsm_src.read(1).astype('float32')
        profile = dsm_src.profile.copy()
        dsm_nodata = dsm_src.nodata
        ndsm_nodata = ndsm_src.nodata

    valid = np.isfinite(dsm) & np.isfinite(ndsm)
    if dsm_nodata is not None:
        valid &= dsm != dsm_nodata
    if ndsm_nodata is not None:
        valid &= ndsm != ndsm_nodata

    nodata = -10000.0
    dtm = np.full(dsm.shape, nodata, dtype='float32')
    dtm[valid] = dsm[valid] - ndsm[valid]

    profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')
    with rasterio.open(out_path, 'w', **profile) as dst:
        dst.write(dtm, 1)
PY
```

Infer DTM cho 14 full raster:

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/infer_eval.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --input_dir datasets/potsdam_dataset/potsdam/rasters/test/dsm \
  --gt_dir datasets/potsdam_dataset/potsdam/rasters/test/dtm_full_from_dsm_minus_ndsm \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1 \
  --tiling
```

Luu y: lenh tren da infer xong 14 `pred_dtm.tif`, nhung phase eval ben trong `infer_eval.py` match sai vi doc split patch `split_dataset_dtm.json`. Do do da chay evaluate rieng:

```bash
MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1/inference \
  --gt_dir datasets/potsdam_dataset/potsdam/rasters/test/dtm_full_from_dsm_minus_ndsm \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1/evaluation \
  --set data.split_json="" data.dtm_dir=dtm
```

Tao/evaluate nDSM tu DTM prediction cho Potsdam:

```bash
# Unclipped
python tools/compute_ndsm_from_dtm.py \
  --inference_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1/inference \
  --dsm_dir datasets/potsdam_dataset/potsdam/rasters/test/dsm \
  --no_clip \
  --output_filename pred_ndsm.tif

MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1/inference \
  --gt_dir datasets/potsdam_dataset/potsdam/rasters/test/ndsm \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_ndsm_unclipped_from_dtm \
  --set data.split_json="" data.dtm_dir=ndsm
```

Voi clipped, `tools/compute_ndsm_from_dtm.py` mac dinh clip:

```bash
python tools/compute_ndsm_from_dtm.py \
  --inference_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1/inference \
  --dsm_dir datasets/potsdam_dataset/potsdam/rasters/test/dsm \
  --output_filename pred_ndsm.tif

MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_dtm_full_cuda_visible_1/inference \
  --gt_dir datasets/potsdam_dataset/potsdam/rasters/test/ndsm \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_ndsm_clipped_from_dtm \
  --set data.split_json="" data.dtm_dir=ndsm
```

Khuyen nghi: dung 2 thu muc inference khac nhau cho clipped va unclipped, hoac dat `--output_filename pred_ndsm_unclipped.tif` roi copy/rename thanh `pred_ndsm.tif` trong thu muc evaluation rieng. `tools/evaluate.py` uu tien file ten `pred_ndsm.tif`.

### Des Moines

Dataset co san:

- DSM: `datasets/des_moines_city/dsm/des_moines.tif`
- DTM GT: `datasets/des_moines_city/dtm/des_moines.tif`
- nDSM GT: `datasets/des_moines_city/ndsm/des_moines.tif`

Trong experiment `potsdam_dtm_pixel_loss_20k` hien co summary nDSM cu:

`experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_full_metrics/results_summary.txt`

Can chay lai cac lenh duoi day de co du DTM, nDSM unclipped va nDSM clipped tu cung `pred_dtm.tif`.

Infer + eval DTM:

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/infer_eval.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --input datasets/des_moines_city/dsm/des_moines.tif \
  --gt_file datasets/des_moines_city/dtm/des_moines.tif \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_dtm \
  --tiling
```

Tao nDSM unclipped:

```bash
mkdir -p experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_unclipped/inference/des_moines

python - <<'PY'
from pathlib import Path
import numpy as np
import rasterio

dsm_path = Path('datasets/des_moines_city/dsm/des_moines.tif')
pred_dtm_path = Path('experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_dtm/inference/des_moines/pred_dtm.tif')
out_path = Path('experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_unclipped/inference/des_moines/pred_ndsm.tif')

with rasterio.open(dsm_path) as dsm_src, rasterio.open(pred_dtm_path) as dtm_src:
    dsm = dsm_src.read(1).astype('float32')
    pred_dtm = dtm_src.read(1).astype('float32')
    profile = dsm_src.profile.copy()
    dsm_nodata = dsm_src.nodata
    dtm_nodata = dtm_src.nodata

valid = np.isfinite(dsm) & np.isfinite(pred_dtm)
if dsm_nodata is not None:
    valid &= dsm != dsm_nodata
if dtm_nodata is not None:
    valid &= pred_dtm != dtm_nodata

nodata = -10000.0
pred_ndsm = np.full(dsm.shape, nodata, dtype='float32')
pred_ndsm[valid] = dsm[valid] - pred_dtm[valid]

profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')
with rasterio.open(out_path, 'w', **profile) as dst:
    dst.write(pred_ndsm, 1)
PY
```

Evaluate nDSM unclipped:

```bash
MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_unclipped/inference \
  --gt_file datasets/des_moines_city/ndsm/des_moines.tif \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_unclipped/evaluation \
  --set data.dtm_dir=ndsm data.split_json=""
```

Tao nDSM clipped:

```bash
mkdir -p experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_clipped/inference/des_moines

python - <<'PY'
from pathlib import Path
import numpy as np
import rasterio

in_path = Path('experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_unclipped/inference/des_moines/pred_ndsm.tif')
out_path = Path('experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_clipped/inference/des_moines/pred_ndsm.tif')

with rasterio.open(in_path) as src:
    arr = src.read(1).astype('float32')
    profile = src.profile.copy()
    nodata = src.nodata

valid = np.isfinite(arr)
if nodata is not None:
    valid &= arr != nodata

arr_clip = arr.copy()
arr_clip[valid] = np.maximum(arr_clip[valid], 0.0)

profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')
with rasterio.open(out_path, 'w', **profile) as dst:
    dst.write(arr_clip, 1)
PY
```

Evaluate nDSM clipped:

```bash
MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_clipped/inference \
  --gt_file datasets/des_moines_city/ndsm/des_moines.tif \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_clipped/evaluation \
  --set data.dtm_dir=ndsm data.split_json=""
```

## Checklist cho dataset moi

1. Chuan bi DSM input:
   - Mot file: dung `--input path/to/dsm.tif`
   - Nhieu file trong thu muc: dung `--input_dir path/to/dsm_dir`

2. Chuan bi GT:
   - Neu co DTM GT that: dung truc tiep file/dir DTM.
   - Neu chi co DSM + nDSM GT va muon DTM target theo logic repo: tao `DTM = DSM - nDSM`.

3. Chay infer DTM:

   ```bash
   CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
   python tools/infer_eval.py \
     --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
     --input_dir path/to/dsm_dir \
     --gt_dir path/to/dtm_gt_dir \
     --output_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm \
     --tiling
   ```

4. Neu eval bi `Found 0 prediction/GT pairs`, chay evaluate rieng:

   ```bash
   MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
   python tools/evaluate.py \
     --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
     --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm/inference \
     --gt_dir path/to/dtm_gt_dir \
     --output_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm/evaluation \
     --set data.split_json="" data.dtm_dir=dtm
   ```

5. Tao nDSM unclipped:

   ```bash
   python tools/compute_ndsm_from_dtm.py \
     --inference_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm/inference \
     --dsm_dir path/to/dsm_dir \
     --no_clip \
     --output_filename pred_ndsm.tif
   ```

6. Evaluate nDSM:

   ```bash
   MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
   python tools/evaluate.py \
     --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
     --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm/inference \
     --gt_dir path/to/ndsm_gt_dir \
     --output_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_ndsm_unclipped/evaluation \
     --set data.split_json="" data.dtm_dir=ndsm
   ```

7. Tao nDSM clipped:

   ```bash
   python tools/compute_ndsm_from_dtm.py \
     --inference_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm/inference \
     --dsm_dir path/to/dsm_dir \
     --output_filename pred_ndsm.tif
   ```

   Chay evaluate nhu buoc 6, nhung doi `--output_dir` sang `<dataset>_ndsm_clipped/evaluation`.

8. Luu y quan trong:
   - Dung thu muc inference rieng cho clipped va unclipped neu muon giu ca hai `pred_ndsm.tif`. Neu ghi cung thu muc, lan sau se overwrite lan truoc.
   - `evaluate.py` tim prediction theo ten target-aware: voi nDSM nen co file `pred_ndsm.tif`; voi DTM nen co file `pred_dtm.tif`.
   - Luon kiem tra log co dong `Target: DTM` hoac `Target: nDSM` dung voi muc tieu danh gia.
   - Luon kiem tra `Found N prediction/GT pairs` dung voi so anh mong doi.
   - GeoTIFF metadata duoc preserve qua pipeline; khong strip CRS/transform khi tu tao raster trung gian.

## Cap nhat danh gia theo nDSM bins (Moi)

Yeu cau moi: Can chay lai danh gia tren du lieu cua ca 3 bo (Potsdam, Kho xang, Des Moines) de:
1. **Chia bin theo do cao cua nDSM (khong phai DTM):** Cac khoang bin la `[0, 2, 5, 10, 15, ..., MAX_HEIGHT]`.
2. **Tuy chinh theo do cao lon nhat cua tung bo du lieu:** Can kiem tra `MAX_HEIGHT` cua nDSM trong tung bo de ve bieu do va chia bin cho dung, khong dung chung 1 khoang bin co dinh neu cac bo co do cao cong trinh/cay coi chenh lech lon.

### Cach thuc hien

**1. Doi voi danh gia DTM:**
DTM duoc danh gia binh thuong ma khong can custom lai dac biet cho dac diem cong trinh (khong can chinh `elevation_bins` theo chieu cao vat the). Chi can chay:

```bash
MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm/inference \
  --gt_dir path/to/dtm_gt_dir \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_dtm/evaluation \
  --set data.split_json="" data.dtm_dir=dtm
```

**2. Doi voi danh gia nDSM (clipped & unclipped):**
Vi target la nDSM, code se tu dong chia bin theo nDSM. Ban can ghi de `elevation_bins` cho phu hop voi dac diem tung bo du lieu da neu o tren:

```bash
MPLCONFIGDIR=/tmp/matplotlib-dsm2dtm \
python tools/evaluate.py \
  --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  --predictions_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_ndsm/inference \
  --gt_dir path/to/ndsm_gt_dir \
  --output_dir experiments/potsdam_dtm_pixel_loss_20k/<dataset>_ndsm/evaluation_ndsm_bins \
  --set data.split_json="" data.dtm_dir=ndsm evaluation.elevation_bins="[0, 2, 5, 10, 15, 20, 25, 30]"
```

*(Luu y: Thay mang `[0, 2, 5, 10, 15, 20, 25, 30]` bang mang goi y o tren tuy thuoc vao viec ban dang danh gia bo Kho xang, Potsdam hay Des Moines).*
