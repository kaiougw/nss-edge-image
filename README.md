# NSS Edge Roughness: Code Explanation

## Functions

### `moving_average(x, w)`

**Compute the average of every window of size `w` in the 1D-array, `x`.**

```python
def moving_average(x, w):
    return np.convolve(x, np.ones(w), 'valid') / w
```

- First, `np.ones(w)` creates an array of length `w` filled with ones (e.g., [1, 1, 1] for `w`=3). This array acts as the smoothing kernel for the convolution; it gives equal weights to neighboring values when calculating the average.
- `np.convolve(x, np.ones(w), 'valid')` slides a window of length `w` over `x` and sums up the elements inside the window.
    - `'valid'` ensures that only points where the kernel fully overlaps with `x` are included.

### `rolling_window(a, window)`

**Take an array `a` and create a “moving window” view with length `window` by sliding the window forward.**

```python
def rolling_window(a, window):
    shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
    strides = a.strides + (a.strides[-1],)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)
```

- `shape[-1]` returns the size of the last dimension of the array `a`. This ensures that it consistently retrieves the size of the last axis.

### `find_nonblack(npy1d, threshold)`

**Find the first index of the elements in the 1D array `npy1d` that is ≥** **`threshold`.**

```python
def find_nonblack(npy1d, threshold):
    mask = npy1d >= threshold
    if not mask.any():
        return -1
    idx = int(mask.argmax())
    return idx if mask[idx] else -1
```

- `idx` = the index of the first value in the `npy1d` array that is **≥** `threshold` (i.e., where the value is bright enough). `argmax()` returns the first index of the maximum values.

This function is later used inside the `process_bmp()` and `plot_charts()` functions to find where the wafer edge starts:

```python
        col1 = img_v[:, 5000]
        col2 = img_v[:, 5500]
        col3 = img_v[:, 10000]
        col4 = img_v[:, 10500]
        col5 = img_v[:, 20000]
        col6 = img_v[:, 21000]
        th_ = 50
        res1 = find_nonblack(col1, th_)
        res2 = find_nonblack(col2, th_)
        res3 = find_nonblack(col3, th_)
        res4 = find_nonblack(col4, th_)
        res5 = find_nonblack(col5, th_)
        res6 = find_nonblack(col6, th_)
        candidates = [res1, res2, res3, res4, res5, res6]
        candidates = [r for r in candidates if r is not None and r >= 0]
        if not candidates:
            print('Invalid NSS bmp file...!')
            return []
        res = int(np.min(candidates))
        c1 = res + 10
        c2 = res + 230
```

<aside>

- Each pixel value ranges from **0 (black)** to **255 (white)**.
- The wafer edge appears as a **bright boundary** in the image (i.e., pixel intensities jump from near 0 to higher values).
</aside>

- `col#`'s sample different horizontal positions across the image:
    - 5000, 5500 (left region)
    - 10000, 10500 (middle)
    - 20000, 21000 (right region)
- To distinguish the wafer edge from the background, `th_50` is set to 50: pixels with intensity **≥** 50 are the surface of the wafer edge and pixels with intensity < 50 are the background.
- Then, the `find_nonblack()` function scans down a column `col#` and finds the first index where brightness ≥ 50. Each `res#`, therefore, returns the row index of where the wafer edge appears in the column. If no pixel meets the threshold, it returns -1.
- `candidates` collects all edge positions (`res#`'s) into one list and removes any that returned -1 or None.
- `res`: taking the minimum of `candidates` ensures that we capture the first visible part of the wafer edge.
- The region of interest on the edge surface is between `res + 10` to `res + 230`.

### `convert_nss_rawimage(img_file)`

```python
def convert_nss_rawimage(img_file):
    img_v = cv2.imread(img_file, cv2.IMREAD_GRAYSCALE)

    if img_v.shape[0] == 384000 and img_v.shape[1] == 512:
        col_u = img_v[:, 5]  # detection upper notch white spot
        col_l = img_v[:, 507]  # detection lower notch white spot
        res_u = 0
        res_l = 0

        for x, val in enumerate(col_u):
            if val >= 254:
                res_u = x
                break
        for x, val in enumerate(col_l):
            if val >= 254:
                res_l = x
                break
```

The code above ensures that the loaded image has a row size of `384000` and a column size of `512`. 

```python
        res = np.max([res_u, res_l])  # upper or lower

        if res > 0:
            end_1 = int((img_v.shape[0] - res) / 1038) - 2
            top_1 = (359 - end_1 + 1)
            img_1 = img_v[res:res + end_1 * 1038, :]
            img_2 = img_v[res - top_1 * 1038:res, :]

            img_v1 = cv2.vconcat([img_1, img_2])
            # print(img_v1.shape)
            for i in range(0, 360):
                # cv2.line(img_v1, (0,i*1038), (45,i*1038), (255, 255, 255), 3)
                # cv2.putText(img_v1, str(i), (10,i*1038+30), cv2.FONT_HERSHEY_SIMPLEX,  1, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.line(img_v1, (img_v1.shape[1] - 45, i * 1038), (img_v1.shape[1], i * 1038), (255, 255, 255), 3)
                cv2.putText(img_v1, str(i), (img_v1.shape[1] - 60, i * 1038 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (255, 255, 255), 1, cv2.LINE_AA)

            img_v1 = cv2.rotate(img_v1, cv2.ROTATE_90_CLOCKWISE)
            img_v1 = cv2.flip(img_v1, 1)  # flip left-right
            # cv2.imwrite('.\\P1276BM\\mjl\\test.png', img_v1)
            return img_v1
        else:
            print("Can't find the notch.")
            return np.array([])
    else:
        print("Invalid Image.")
        return np.array([])
```

### `plot_charts()`

**Process `.bmp` file and display the annotated wafer edge image, chart, and summary table.**

```python
def plot_chart(bmpfile):
    import base64
    import streamlit.components.v1 as components
    f = bmpfile
    nss_img_path = os.path.dirname(bmpfile) + '/'
    img_file = bmpfile
    img_v = convert_nss_rawimage(img_file)
    if img_v is None or img_v.size == 0:
        print('Invalid NSS bmp file...!')
        return []

    mv_sdev_window_1 = 1038
    if img_v.shape[1] < (360 * mv_sdev_window_1):
        print('Invalid NSS bmp file...!')
        return []
    else:
        col1 = img_v[:, 5000]
        col2 = img_v[:, 5500]
        col3 = img_v[:, 10000]
        col4 = img_v[:, 10500]
        col5 = img_v[:, 20000]
        col6 = img_v[:, 21000]
        th_ = 50
        res1 = find_nonblack(col1, th_)
        res2 = find_nonblack(col2, th_)
        res3 = find_nonblack(col3, th_)
        res4 = find_nonblack(col4, th_)
        res5 = find_nonblack(col5, th_)
        res6 = find_nonblack(col6, th_)
        candidates = [res1, res2, res3, res4, res5, res6]
        candidates = [r for r in candidates if r is not None and r >= 0]
        if not candidates:
            print('Invalid NSS bmp file...!')
            return []
        res = int(np.min(candidates))
        # range of interest:
        c1 = res + 10
        c2 = res + 230

        # column stdev
        roi = img_v[c1:c2, :].astype(np.float32)
        a0_0 = np.max(roi, axis=0) - np.min(roi, axis=0)  # for each column (angle), compute (max-min) over the rows within range of interest
        a0_1 = np.std(roi, axis=0)  # for each column (angle), compute standard deviation over the rows within range of interest
        x = np.arange(0, a0_1.shape[0])

        # a01_0=a0_0-np.mean(a0_0)  #1038
        a01_0 = a0_0 - np.min(a0_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3])  # 1038
        a01_1 = np.std(rolling_window(a0_1, mv_sdev_window_1), 1) ** 2  # 1038
        # angles
        ax_0 = x / mv_sdev_window_1  # 1038
        ax_1 = moving_average(x / mv_sdev_window_1, mv_sdev_window_1)  # 1038

        # Ra & Q95
        a02_0 = a01_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3]
        a02_1 = a01_1[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3]

        Ra_0 = np.sum(np.abs(a02_0)) / a02_0.shape[0]
        Q99_0 = np.percentile(a02_0, 99, axis=0)
        Q90_0 = np.percentile(a02_0, 90, axis=0)
        Q50_0 = np.percentile(a02_0, 50, axis=0)

        Ra_1 = np.sum(np.abs(a02_1)) / a02_1.shape[0]
        Q99_1 = np.percentile(a02_1, 99, axis=0)
        Q90_1 = np.percentile(a02_1, 90, axis=0)
        Q50_1 = np.percentile(a02_1, 50, axis=0)

        # rpt.append([img_file,Ra_0,Q50_0,Q90_0,Q99_0,Ra_1,Q50_1,Q90_1,Q99_1])

        # 360 ra
        rpt_360 = []
        for i in range(3, 358):
            a_0 = a01_0[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]
            a_1 = a01_1[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]

            a_0_98 = np.percentile(a_0, 98, axis=0)
            ra_0 = np.mean(a_0_98)
            ra_1 = np.sum(np.abs(a_1)) / a_1.shape[0]
            rpt_360.append([i, ra_0, ra_1])

        # find peaks
        a_360_x = np.array(rpt_360)[:, 0]
        a_360_y0 = np.array(rpt_360)[:, 1]  # y-axis for raw Ra
        a_360_y1 = np.array(rpt_360)[:, 2]  # y-axis for moving average
        idx_min0, idx_max0 = turning_points(a_360_y0)
        idx_min1, idx_max1 = turning_points(a_360_y1)
        rpt_360_peaks0 = []
        rpt_360_peaks1 = []

        for i in idx_max0:
            rpt_360_peaks0.append([a_360_x[i], a_360_y0[i]])
        for i in idx_max1:
            rpt_360_peaks1.append([a_360_x[i], a_360_y1[i]])

        arr0 = np.array(rpt_360_peaks0)
        arr1 = np.array(rpt_360_peaks1)
        a_360_peaks0 = arr0[arr0[:, 1].argsort()]
        a_360_peaks1 = arr1[arr1[:, 1].argsort()]

        # Vectorized drawing should be faster than the block of code above
        i_start = mv_sdev_window_1 * 3
        i_end = a0_1.shape[0] - mv_sdev_window_1 * 3
        x0 = np.arange(i_start, i_end, dtype=np.int32)
        x2 = x0 + int(mv_sdev_window_1 / 2)  # shift x for moving-average curve

        # Raw
        y0 = (a01_0[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y0 = np.clip((img_v.shape[0] - y0 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        # Moving average
        y2 = (a01_1[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y2 = np.clip((img_v.shape[0] - y2 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        pts_raw = np.stack([x0, y0], axis=1).reshape(-1, 1, 2).astype(np.int32)
        pts_mv = np.stack([x2, y2], axis=1).reshape(-1, 1, 2).astype(np.int32)
        # Draw lines
        cv2.polylines(img_v, [pts_raw], isClosed=False, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(img_v, [pts_mv], isClosed=False, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)

    if len(img_v.shape) == 2:  # if image is 2D or not, convert to RGB format
        img_show = cv2.cvtColor(img_v, cv2.COLOR_GRAY2RGB)
    else:
        img_show = cv2.cvtColor(img_v, cv2.COLOR_BGR2RGB)

    img_height = 250
    h, w = img_show.shape[:2]
    scale = img_height / float(h)
    scaled_w, scaled_h = int(w * scale), int(img_height)
    img_disp = cv2.resize(img_show, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)  # resize image using OpenCV

    # Convert img_disp to Base64-encoded png so that it can be embedded in html
    if img_disp.dtype != np.uint8:  # image must be uint8 for OpenCV
        img_disp = np.clip(img_disp, 0, 255).astype(np.uint8)
    img_disp = np.ascontiguousarray(img_disp)  # ensure the array is stored continuously in memory

    b64 = None

    # 1) Try OpenCV PNG
    try: # imencode() effectively convert image into a byte stream in a specified image format (png)
        ok, buf = cv2.imencode(".png", img_disp, [int(cv2.IMWRITE_PNG_COMPRESSION), 3]) # set compression level 0-9; 3 is moderate compression
        if ok:
            b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            # buf.tobytes() converts compressed image to bytes
            # base64.b64encode(...).decode("ascii") converts those bytes to a Base64 ASCII string
            # "data:image/png;base64,..." prefix makes it usable directly in an HTML <img> tag
    except Exception:
        b64 = None

    if b64 is not None: # if the image is successfully Base64-encoded...
        # horizontally scrollable wafer image
        html = f"""
        <div style="overflow-x:auto; overflow-y:hidden; white-space:nowrap; width:100%; background:#111; ">
            <img src="{b64}"style="display:inline-block; height:{scaled_h}px; image-rendering:auto;" draggable="false" />
        </div>
        """
        # overflow-x:auto allows horizontal scrolling
        components.html(html, height=min(scaled_h + 24, 4000), scrolling=False) # no vertical scrolling
```

## User Interface

### File Navigation

The shared drive options are limited to `H`, `M`, and `Z` drives — `M` and `Z` drives contain raw data. `f"{d}:/".replace("/", os.sep)` creates “H:/”, “M:/”, and “Z:/” and normalizes the directory separator (“/”) according to the user’s operating system (for example, “\” for Windows OS).

```python
drive = [f"{d}:/".replace("/", os.sep) for d in ["H", "M", "Z"] if 
						os.path.exists(f"{d}:/".replace("/", os.sep))]

path_selection = st.empty()
selected_drive = st.selectbox("Select a shared drive", network, key="selected_drive", 
															label_visibility="collapsed", index=None, placeholder="Select a shared drive")
if not isinstance(selected_drive, str):
    st.stop()
ROOT = selected_drive

...

selected_folder = False
if isinstance(selected_drive, str) and selected_drive.startswith(("M", "Z")):
    selected_folder = st.selectbox("Select a bevel folder", ["EDL", "EDU", "SPX"], key="selected_folder", 
																   label_visibility="collapsed", index=None, placeholder="Select a folder")
    if not isinstance(selected_folder, str):
        st.stop()
    ROOT = os.path.join(selected_drive, selected_folder)
    
    if selected_folder == "SPX":
        ebin_folder = os.path.join(ROOT, "EBIN_Photos")
        if os.path.isdir(ebin_folder):
            ROOT = ebin_folder
        else:
            st.stop()
```

If either `M` or `Z` drive is selected, the directory options are limited to `EDL`, `EDU`, and `SPX`. Then, if `SPX` folder is selected, it auto-navigate through `EBIN_Photos` folder as the end of this directory contains `.7z` files, which in turn contain `.bmp` files.

The following code loops through and scans each directory until a `.zip` or `.7z` file is found:

```python
    while True:
        try:
            with os.scandir(current_path) as it:
                dirs = sorted([e.name for e in it if e.is_dir()])

                path_selection.markdown(f"`{current_path}`")

        except FileNotFoundError:
            st.error("Path not found.")
            st.stop()
            
        ...
        
        if len(dirs) == 0:
            st.error(f"No .zip or .7z files found under: {current_path}")
            st.stop()

        if len(dirs) == 1:
            only = dirs[0]
            current_path = os.path.join(current_path, only)
        else:
            selected_dir = st.selectbox("Select a folder", dirs, key=f"dir_select_level_{level}", label_visibility="collapsed", index=None, placeholder="Select a folder")
            if not isinstance(selected_dir, str):
                st.stop()

            current_path = os.path.join(current_path, selected_dir)
            level += 1
```

First, it finds entries within a directory and filters out those that are not a folder (i.e., only directories are kept). 

- If it finds no more folders or `.zip` or `.7z` files under the current directory (`if len(dirs) == 0`), then it returns an error message.
- If it finds exactly one folder under the current directory (`if len(dirs) == 1`), then it “auto-skips” the only folder (i.e., it automatically proceeds to the folder so that the user does not need to manually select the single folder).
- If it finds multiple folders under the current directory, then it allows the user to select a folder from the dropdown menu. Once selected, it proceeds to the next level and repeats the loop.

```python
        with os.scandir(current_path) as it:
            zips = sorted([e.name for e in it if e.is_file() and (e.name.lower().endswith(".zip") or
                          (e.name.lower().endswith(".7z") and ("edl_2" in e.name.lower() or "edu_2" in e.name.lower())))])

        if zips:
            waferid = st.multiselect("Select one or more **.zip** or **.7z** files. The .bmp files will be extracted.",
                                     zips, key=f"zip_select_{current_path}", placeholder="Select .zip or .7z files")
            if not waferid:
                st.stop()

            if len(waferid) > 1:
                st.warning("CAUTION: Selecting multiple files will require longer processing time.")

            selected_zips = [os.path.join(current_path, name) for name in waferid]
            path_selection.markdown(f"`{current_path}`")
            break
```

Each time the directory is scanned, it also collects files, if they exist, that are:

- `.zip` files, or
- `.7z` files that contain “EDL_2” or “EDU_2” in the filename

If they exist, then the auto-navigation stops and it allows the user to select one or more `.zip` or `.7z` files from the dropdown menu. The loop ends here.
