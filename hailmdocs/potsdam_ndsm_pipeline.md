# Potsdam nDSM Generation Pipeline

Pipeline tao nDSM (Normalized Digital Surface Model) 32-bit float tu bo du lieu ISPRS Potsdam phuc vu training ControlNet DSM2DTM.

---

## 1. Khai niem co ban

### DSM (Digital Surface Model) — Mo hinh be mat so

DSM la anh raster (luoi diem) ghi lai do cao be mat trai dat **bao gom tat ca vat the**: mat dat, toa nha, cay coi, xe co.

```
DSM value tai (x,y) = do cao be mat tai toa do (x,y) tinh tu muc nuoc bien (m)
```

Vi du: Tai Potsdam, mat dat co do cao ~35-45m, noc toa nha ~50-70m.

**Dac diem file Potsdam**: GeoTIFF float32, 6000x6000 pixel, resolution 0.05m (5cm), CRS EPSG:32633.

### DTM (Digital Terrain Model) — Mo hinh dia hinh

DTM la anh raster chi ghi lai do cao **mat dat tran** (bare earth). Toa nha va cay coi da bi loai bo, chi con terrain.

```
DTM value tai (x,y) = do cao mat dat tai (x,y), KE CA duoi toa nha
```

DTM duoi toa nha duoc **uy tinh** (interpolate) tu cac diem mat dat xung quanh, vi camera/LiDAR khong the "nhin xuyen" qua toa nha.

### nDSM (Normalized Digital Surface Model) — Do cao vat the

nDSM = DSM - DTM. Gia tri nDSM cho biet **chieu cao cua vat the** tren mat dat.

```
nDSM = 0    → mat dat (duong, via he, bai co)
nDSM = 5m   → cay thap hoac hang rao
nDSM = 12m  → nha 4 tang
nDSM = 25m  → toa nha cao tang
```

**Tai sao can nDSM?** Trong project DSM2DTM, ControlNet hoc cach chuyen DSM (co toa nha) thanh DTM (khong toa nha). nDSM la ground truth cho biet chinh xac do cao tung vat the can loai bo.

### Point Cloud — Dam may diem 3D

Point cloud la tap hop cac diem (x, y, z) trong khong gian 3D. Moi diem dai dien mot phep do toa do.

**Nguon goc**:
- **LiDAR**: Tia laser phat tu may bay, phan xa tu be mat → do khoang cach. Uu diem: xuyen duoc tan la cay (nhieu return), do chinh xac cao (~cm). Nhuoc diem: dat tien.
- **Photogrammetry (chup anh)**: Chup anh tu nhieu goc, dung thuat toan SfM/MVS de tinh toa do 3D. Uu diem: re, anh mau. Nhuoc diem: khong xuyen duoc tan la, nhieu hon LiDAR.

**Potsdam**: Dung photogrammetry (Trimble INPHO 5.6), khong phai LiDAR.

### COPC (.copc.laz) — Cloud Optimized Point Cloud

- **.laz**: Format nen point cloud (Compressed LAZ). Tiet kiem ~70-80% dung luong so voi .las.
- **.copc.laz**: Phien ban "Cloud Optimized" — co them spatial index ben trong, cho phep doc mot vung nho ma khong can tai toan bo file.
- **Noi dung**: Moi diem co (X, Y, Z, classification, intensity, return_number, ...).
- **Classification**: 0=unclassified, 2=ground, 1=non-ground (sau khi chay ground filter).

### GeoTIFF — Anh raster co toa do

GeoTIFF = TIFF + thong tin toa do. Gom 2 thanh phan quan trong:

1. **CRS (Coordinate Reference System)**: He toa do. Potsdam dung EPSG:32633 (UTM zone 33N, don vi meter).
2. **Affine Transform**: Ma tran 2x3 chuyen doi pixel (row, col) → toa do thuc (x_geo, y_geo):
   ```
   x_geo = a * col + b * row + c
   y_geo = d * col + e * row + f
   
   Voi Potsdam:
   a = 0.05   (pixel width = 0.05m)
   b = 0      (no rotation)
   c = x_min  (toa do X goc trai tren)
   d = 0      (no rotation)
   e = -0.05  (pixel height, am vi Y giam tu tren xuong)
   f = y_max  (toa do Y goc trai tren)
   ```

### World File (.tfw)

File text 6 dong chua Affine transform, dung khi GeoTIFF khong nhung CRS:
```
0.05          ← pixel width (a)
0             ← rotation (b)  
0             ← rotation (d)
-0.05         ← pixel height (e, am = north-up)
367876.525    ← X center of upper-left pixel (c + a/2)
5807062.575   ← Y center of upper-left pixel (f + e/2)
```

---

## 2. Cac file du lieu Potsdam

### File dau vao (tu ISPRS)

| File | Format | Kich thuoc | Y nghia | Dung duoc? |
|------|--------|------------|---------|------------|
| `dsm_potsdam_02_10.copc.laz` | COPC LAZ | 52MB | **DSM point cloud** — 36M diem tren grid 6000x6000, float. Day la du lieu goc chinh xac nhat. | **CO** — Nguon du lieu duy nhat |
| `dsm_potsdam_07_13.tif` | JPEG uint8 | 3.7KB | Thumbnail DSM — 960x960, tat ca pixel = 255. Khong phai DSM thuc. | **KHONG** — Chi la preview |
| `dsm_potsdam_07_13.tfw` | Text | 156B | World file cho thumbnail | **KHONG** — Tuong ung voi thumbnail |
| `dsm_potsdam_02_10_normalized_lastools.jpg` | JPEG uint8 | 38KB | nDSM reference — 800x800, don vi decimet (value × 0.1 = meter), clipping tai 25.5m | **KHONG** cho training — Chi dung de so sanh |
| `call_normalisation.sh` | Bash script | — | Script goc ISPRS mo ta cach tao nDSM bang LAStools | Tham khao |

### Tai sao KHONG dung nDSM 8-bit co san?

File `*_normalized_lastools.jpg` co 3 van de nghiem trong:

1. **8-bit uint8**: Chi co 256 gia tri (0-255). Do cao thuc 0-25.5m bi luong tu hoa thanh 256 bac → sai so ~0.1m/bac.
2. **Don vi decimet + scale 10**: Gia tri pixel = do cao (m) × 10. Vay max = 255/10 = **25.5m**. Bat ky toa nha nao cao hon 25.5m deu bi **clip** ve 255.
3. **JPEG compression**: Nen lossy lam mat chi tiet. Cac pixel mat dat le ra = 0 nhung bi nhieu JPEG thanh 1-5 (0.1-0.5m).

→ Neu dung lam ground truth training, model se hoc sai: target bi clip, bi nhieu, va mat do chinh xac.

### File dau ra (pipeline tao ra)

| File | Format | Kich thuoc | Y nghia |
|------|--------|------------|---------|
| `rasters/dsm/dsm_potsdam_02_10.tif` | GeoTIFF float32 | ~137MB | **DSM raster** — Reshape tu point cloud. Moi pixel = do cao be mat (m). CRS EPSG:32633. |
| `rasters/dtm/dtm_potsdam_02_10.tif` | GeoTIFF float32 | ~137MB | **DTM raster** — Tao tu CSF ground filtering + interpolation. Moi pixel = do cao mat dat (m). Vung duoi toa nha da duoc interpolate. |
| `rasters/ndsm/ndsm_potsdam_02_10.tif` | GeoTIFF float32 | ~137MB | **nDSM raster** — = DSM - DTM, clip < 0 → 0. Moi pixel = chieu cao vat the (m). **Day la target cho training.** |
| `patches/dsm/dsm_potsdam_02_10_r03_c07.tif` | GeoTIFF float32 | ~1MB | **DSM patch 512x512** — Manh cat tu DSM lon. `r03_c07` = hang 3, cot 7. **Input (condition) cho ControlNet.** |
| `patches/ndsm/ndsm_potsdam_02_10_r03_c07.tif` | GeoTIFF float32 | ~1MB | **nDSM patch 512x512** — Manh cat tuong ung. Cung ten voi DSM patch → de ghep cap. **Target cho ControlNet.** |
| `stats.json` | JSON | ~1KB | **Thong ke normalization** — global min/max/mean/std cho DSM va nDSM. Dung de cau hinh training. |
| `split_dataset.json` | JSON | ~50KB | **Train/val/test split** — Danh sach cap (dsm, ndsm) cho moi tap. Split theo tile de tranh data leakage. |

---

## 3. Thuat toan CSF (Cloth Simulation Filter)

### Nguyen ly hoat dong

CSF la thuat toan phan loai diem mat dat (ground classification) cho point cloud. Nguyen ly giong nhu "tha vai xuong dat":

```
Buoc 1: Lat nguoc point cloud (Z → -Z)
         Mat dat tro thanh "dinh cao nhat"
         Toa nha tro thanh "ho sau"

Buoc 2: Tha mot tam vai (cloth mesh) roi tu tren xuong
         Vai chiu trong luc, roi xuong
         Vai KHONG lot duoc qua "dinh" (= mat dat sau khi lat)
         Vai ROI VAO "ho" (= toa nha sau khi lat) nhung khong cham day

Buoc 3: Sau khi vai on dinh:
         Diem gan vai (khoang cach < threshold) = GROUND
         Diem xa vai (khoang cach >= threshold) = NON-GROUND
```

Minh hoa (mat cat):

```
Point cloud goc:           Point cloud lat nguoc + vai:
                           
  ____                       _______cloth_______
 |    |   /\                |      |   \/
 |    |  /  \               |      |  /  \
 | BLD| / TREE \            | BLD  | / TREE \
_|    |/        \___        |______|/________\___
  GROUND                      "GROUND" (dinh)
```

### Parameters va y nghia

| Parameter | Default | Y nghia | Anh huong |
|-----------|---------|---------|-----------|
| `cloth_resolution` | 2.0m | Kich thuoc o luoi cua vai. Nho hon = vai chi tiet hon, bam sat terrain hon | **Anh huong nhieu nhat**. 0.5m → mesh 600x600, 2.0m → mesh 150x150 |
| `rigidness` | 3 | Do cung vai. 1=mem (nui), 2=trung binh, 3=cung (phang) | Potsdam phang → dung 3. Vai cung khong bi "chui vao" footprint toa nha |
| `class_threshold` | 0.5m | Khoang cach max tu diem den vai de tinh la ground | Nho hon = phan loai chat hon, nhung co the miss ground gan building edge |
| `iterations` | 500 | So buoc mo phong vat ly | 500 la du. Tang khong cai thien dang ke |
| `bSloopSmooth` | False | Lam min do doc sau khi loc | Potsdam phang → khong can |

### Ket qua benchmark tren tile 02_10

| Config | Correlation | RMSE (m) | MAE (m) | CSF Time |
|--------|-------------|----------|---------|----------|
| **cloth=2.0, rigid=3, thresh=0.5** | 0.9821 | **1.055** | **0.926** | **1.7s** |
| cloth=0.5, rigid=3, thresh=0.5 | 0.9871 | 1.098 | 0.989 | 8.8s |
| cloth=1.0, rigid=3, thresh=0.5 | 0.9853 | 1.081 | 0.964 | 2.5s |
| cloth=0.5, rigid=3, thresh=0.3 | 0.9867 | 1.071 | 0.952 | 8.6s |
| cloth=0.5, rigid=3, slope=True | 0.9878 | 1.119 | 1.010 | 12.5s |

**Chon cloth=2.0** vi RMSE thap nhat (1.055m). Correlation thap hon do cloth coarse hon, nhung chinh xac hon ve gia tri tuyet doi.

---

## 4. Quy trinh xu ly (Pipeline)

### Tong quan

```
.copc.laz  →  Read Points  →  CSF Ground Filter  →  Interpolate DTM  →  nDSM = DSM - DTM
                  ↓                    ↓                    ↓                     ↓
              DSM raster       ground/non-ground       DTM raster           nDSM raster
             (float32 .tif)       indices             (float32 .tif)       (float32 .tif)
                                                                                ↓
                                                                    Sliding Window Crop
                                                                           ↓
                                                                  512x512 patches (.tif)
                                                                           ↓
                                                                   Stats + Split JSON
```

### Buoc 1: Doc point cloud

```python
f = laspy.read("dsm_potsdam_02_10.copc.laz")
x, y, z = f.x, f.y, f.z  # 36M diem, float64
```

- Doc file .copc.laz bang thu vien `laspy`
- Ket qua: 3 mang (x, y, z), moi mang 36 trieu phan tu
- Bo nho: ~0.8 GB

### Buoc 2: Tao DSM raster tu point cloud

Vì point cloud Potsdam la **regular grid** (6000 unique X × 6000 unique Y = 36M diem deu), viec chuyen thanh raster rat don gian:

```python
# Tim grid dimensions
x_unique = np.sort(np.unique(np.round(x, 2)))  # 6000 gia tri X
y_unique = np.sort(np.unique(np.round(y, 2)))[::-1]  # 6000 gia tri Y (giam dan, north-up)
resolution = 0.05  # m

# Map moi diem ve vi tri grid
col = round((x - x_min) / resolution)  # cot trong raster
row = round((y_max - y) / resolution)  # hang trong raster (Y giam = row tang)

# Dien gia tri Z vao raster
dsm[row, col] = z
```

- Ket qua: mang 6000×6000 float32 (137 MB)
- Thoi gian: ~5 giay
- 0 NaN (moi diem deu co vi tri)

### Buoc 3: CSF Ground Filtering

```python
csf = CSF.CSF()
csf.setPointCloud(xyz)  # [36M, 3] float64
csf.params.cloth_resolution = 2.0
csf.params.rigidness = 3
csf.params.class_threshold = 0.5
csf.do_filtering(ground, non_ground)
```

- Ket qua: 2 danh sach chi so (index)
  - `ground_indices`: ~22M diem (62%) — la mat dat
  - `non_ground_indices`: ~14M diem (38%) — la toa nha/cay
- Thoi gian: ~2 giay
- Bo nho: ~1.3 GB (XYZ + cloth mesh)

### Buoc 4: Interpolation DTM (Phuong phap Hybrid)

Van de: Sau CSF, 38% pixel (vung toa nha/cay) **khong co gia tri DTM**. Can "doan" do cao mat dat phia duoi cac vat the nay.

**Phuong phap Hybrid** (nhanh nhat, 8.7s, 0 NaN):

```python
# 1. Tao DTM grid, chi co gia tri tai ground positions
dtm = np.full((6000, 6000), NaN)
dtm[ground_rows, ground_cols] = z[ground_indices]

# 2. Tim ground pixel gan nhat cho moi lo hong
_, nearest = distance_transform_edt(~valid_mask, return_indices=True)
# nearest[0], nearest[1] = row, col cua ground pixel gan nhat

# 3. Dien gia tri ground gan nhat vao TOAN BO lo hong
dtm_filled = dtm[nearest[0], nearest[1]]
# → 0 NaN con lai

# 4. Gaussian smooth (lam muot ranh gioi)
dtm_smooth = gaussian_filter(dtm_filled, sigma=5)

# 5. BLEND: giu nguyen ground values goc, chi smooth o lo hong
dtm_final = where(valid_mask, dtm_original, dtm_smooth)
```

**Tai sao Blend?**
- Ground values goc → CHINH XAC tai cac diem do duoc
- Smoothed values → MUOT tai vung interpolate (duoi toa nha)
- Khong bi mo tai ranh gioi ground/non-ground

### Buoc 5: Tinh nDSM

```python
ndsm = DSM - DTM
ndsm = np.clip(ndsm, 0, None)  # Clip gia tri am → 0
```

- Gia tri am xuat hien do sai so interpolation (DTM > DSM tai mot so pixel ranh gioi)
- Clip ve 0 vi vat ly khong co chieu cao am

### Buoc 6: Sliding Window Crop

Cat moi tile 6000×6000 thanh nhieu patch 512×512 voi overlap:

```
Tile 6000×6000:
┌──────────────────────────────────┐
│  ┌───┬───┬───┬───┬───...        │
│  │512│   │   │   │              │
│  ├───┤   │   │   │              │
│  │   │512│   │   │              │
│  │←stride=512→│   │              │
│  │   │   │512│   │              │
│  ...                             │
└──────────────────────────────────┘

stride = 512 → overlap = 512 - 512 = 0 pixel
So patch/hang = floor((6000-512)/512) + 1 ≈ 12
Tong so patch/tile ≈ 12 × 12 = 144
```

**Kiem tra valid_fraction**: Patch o ria tile co the chua pixel ngoai ranh gioi (fill = nodata). Chi dem pixel **co gia tri thuc** (≠ nodata_value):

```python
valid_fraction = count(pixel != nodata_value) / (512 * 512)
if valid_fraction < 0.95:
    skip patch  # Bo qua patch co >5% nodata
```

**Giu nguyen geo-metadata**: Moi patch luu kem Affine transform rieng:
```python
patch_transform = src.window_transform(Window(x, y, 512, 512))
# → Affine cho chinh xac vi tri dia ly cua patch nay
```

### Buoc 7: Stats + Split

**Stats**: Tinh global min/max/mean/std cho tat ca patches → luu `stats.json`. Dung de cau hinh normalization khi training.

**Split**: Chia train/val/test **theo tile** (khong theo patch) de tranh data leakage:
- Neu 2 patch overlap cung tile nam o train va val → model "hoc thuoc" du lieu val
- Split theo tile: toan bo patches cua 1 tile chi nam trong 1 tap

---

## 5. So sanh voi script LAStools goc

### Quy trinh ISPRS (call_normalisation.sh)

```bash
# 1. Convert format
las2las -i file.asc -olaz          # ASCII → LAZ

# 2. Ground classification
lasground_new -i file.laz -city -bulge 1 -olaz
# -city: mode do thi (xu ly toa nha lon)
# -bulge 1: cho phep terrain "phong len" 1m giua toa nha

# 3. Normalize heights (Z → height above ground)
lasheight -i file_1.laz -replace_z -drop_below 1 -olaz
# -replace_z: thay Z bang chieu cao tren mat dat
# -drop_below 1: bo noise < 1 decimet (0.1m)

# 4. Rasterize → JPG
las2dem -i file_1_1.laz -step 0.05 -scale 10 -o file.jpg
# -step 0.05: resolution 5cm
# -scale 10: nhan gia tri x10 (m → dm)
# Output JPEG uint8: max 255 = 25.5m
```

### So sanh

| | LAStools (ISPRS) | Pipeline CSF (cua ta) |
|---|---|---|
| Ground filter | `lasground_new -city` (commercial) | CSF cloth simulation (open source) |
| License | Phai tra phi, free version them noise | Hoan toan mien phi |
| Output format | JPG 8-bit, decimet | **GeoTIFF float32, meters** |
| Do chinh xac | Max 25.5m (clipping) | **Khong gioi han** (28.1m max observed) |
| JPEG artifacts | Co (ground ≠ 0) | **Khong** (ground = chinh xac 0) |
| Correlation | Reference (1.0) | **0.9821** |
| RMSE vs reference | 0 | **1.055m** |

**Ket luan**: Pipeline CSF cho output **chat luong cao hon** LAStools 8-bit (float32, khong clip, khong JPEG artifacts), voi correlation 0.98 so voi reference.

---

## 6. Tinh tuong thich voi training pipeline hien tai

Output patches dung truc tiep voi `PairedDSMDataset` co san:

```yaml
data:
  data_root: "datasets/potsdam/patches"
  dsm_dir: "dsm"          # Input: DSM patches
  dtm_dir: "ndsm"         # Target: nDSM patches (ten config la "dtm" nhung load nDSM)
  split_json: "datasets/potsdam/split_dataset.json"
  crop_size: 512           # Patch da la 512x512, khong can crop them
  normalization: "log_global"
  dsm_global_min: 33.0     # Tu stats.json
  dsm_global_max: 72.0
  dtm_global_min: 0.0      # nDSM min
  dtm_global_max: 40.0     # nDSM max
output:
  unit: "m"                # Potsdam dung met (khong phai feet)
```
