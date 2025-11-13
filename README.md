# Code Explanation

## Functions

### `convert_nss_rawimage(img_file)`

**Process a raw `.bmp` image and detect the notch position to reconstruct the continuous wafer edge image.**

```python
def convert_nss_rawimage(img_file):
    img_v = cv2.imread(img_file, cv2.IMREAD_GRAYSCALE)

    if img_v.shape[0] == 384000 and img_v.shape[1] == 512:
        col_u = img_v[:, 5]
        col_l = img_v[:, 507]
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
                
        res = np.max([res_u, res_l])
```

- `img_v.shape[0] == 384000 and img_v.shape[1] == 512` ensures that the loaded image has a row length (i.e., height of the image) of `384000` pixels and a column length (i.e., width of the image) of `512` pixels.

<aside>

Note: A raw `.bmp` file is a vertically long image.

</aside>

- **Finding the notch**: `col_u` and `col_l` sample two vertical slices near the left (column 5) and right (column 507) edges of the image. These columns are used to detect notch white spots `val >= 254`. `res_u` and `res_l` store the **row index** where a pixel’s brightness ≥ 254. `break` ensures that only the first index is captured. `res = np.max([res_u, res_l])` finds the actual notch position (one of `res_u` or `res_l` would remain `= 0`).

```python
        if res > 0:
            end_1 = int((img_v.shape[0] - res) / 1038) - 2
            top_1 = (359 - end_1 + 1)
            img_1 = img_v[res:res + end_1 * 1038, :]
            img_2 = img_v[res - top_1 * 1038:res, :]

            img_v1 = cv2.vconcat([img_1, img_2])
```

If the notch is found `res > 0` (`res` is the row index of the notch), then:

- `end_1` finds the **number of degrees** from the notch to the end of the image:

$$
end_1=((384000-res)/1038)-2
$$

- `top_1` finds the **number of degrees** from the top of the image to the notch:

$$
top_1=359-end_1+1
$$

- `img_1` is the part of the image **after** the notch: all column data from the row indices `res` to `res + end_1 * 1038`.
- `img_2` is the part of the image **before** the notch: all column data from the row indices `res - top_1 * 1038` to `res`.
    - `* 1038` converts `end_1` and `top_1` to pixels (or indices).
- `cv2.vconcat([img_1, img_2])` concatenates the two parts of the image and creates a continuous wafer edge image `img_v1`.

```python
            for i in range(0, 360):
                cv2.line(img_v1, (img_v1.shape[1] - 45, i * 1038), (img_v1.shape[1], i * 1038), (255, 255, 255), 3)
                cv2.putText(img_v1, str(i), (img_v1.shape[1] - 60, i * 1038 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (255, 255, 255), 1, cv2.LINE_AA)

            img_v1 = cv2.rotate(img_v1, cv2.ROTATE_90_CLOCKWISE)
            img_v1 = cv2.flip(img_v1, 1)
            return img_v1
        else:
            print("Can't find the notch.")
            return np.array([])
    else:
        print("Invalid Image.")
        return np.array([])
```

- `cv2.line(...)` draws a line in the concatenated image `img_v1` along the right edge with spacing `i * 1038` corresponding to 1-degree intervals.
- `cv2.putText(...)` labels `img_v1` with the degree number.
- `cv2.rotate(...)` rotates `img_v1` 90 degrees.

<aside>

Note: The annotated `.bmp` file is now a horizontally long image.

</aside>

- `cv2.flip(...)` flips `img_v1` horizontally.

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

**This function is called inside the `process_bmp()` and `plot_charts()` functions to locate the wafer edge position:**

```python
        ...
        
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
				roi = img_v[c1:c2, :].astype(np.float32)
				
				...
```

- `colX`'s sample different horizontal positions across the image:
    - 5000, 5500 (left region)
    - 10000, 10500 (middle)
    - 20000, 21000 (right region)
- To distinguish the wafer edge from the background, `th_50` is set to 50: pixels with intensity **≥** 50 are the surface of the wafer edge and pixels with intensity < 50 are the background.

<aside>

- Each pixel value (i.e., pixel intensity) ranges from **0 (black)** to **255 (white)**.
- The wafer edge appears as a **bright boundary** in the image (i.e., pixel intensities jump from near 0 to higher values).
</aside>

- Then, the `find_nonblack()` function scans down a column `colX` and finds the first index where brightness ≥ 50. Each `resX`, therefore, returns the row index of where the wafer edge appears in the column. If no pixel meets the threshold, it returns -1.
- `candidates` collects all edge positions (`resX`'s) into one list and removes any that returned -1 or None.
- `res`: taking the minimum of `candidates` ensures that we capture the first visible part of the wafer edge.
- The range of interest `roi` on the edge surface is between `res + 10` to `res + 230`.

### `rolling_window(a, window)`

**Take an array `a` and create a “moving window” view with length `window` by sliding the window forward.**

```python
def rolling_window(a, window):
    shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
    strides = a.strides + (a.strides[-1],)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)
```

- `shape[:-1]` returns the size of all dimensions except for the last one.
    - If `a` is a 1D array, then `a.shape[:-1] = ()`.
- `shape[-1]` returns the size of the last dimension of the array `a`. This ensures that it consistently retrieves the size of the last axis.
- `strides` returns the number of bytes that must be skipped in memory from one element to the next along a specific dimension of the array `a`.
- `strides[-1]` returns the stride of the last dimension of the array `a`.
- `np.lib.stride_tricks.as_strided()` creates a view into the array with the given shape and strides.

**This function is called inside the `process_bmp()` and `plot_charts()` functions to create a sliding window view of the array `a0_1` (the standard deviations over the rows within the range of interest `roi`):**

```python
        ...
        
        res = int(np.min(candidates))
        c1 = res + 10
        c2 = res + 230
        roi = img_v[c1:c2, :].astype(np.float32)
 
        a0_0 = np.max(roi, axis=0) - np.min(roi, axis=0)
        a0_1 = np.std(roi, axis=0)
        x = np.arange(0, a0_1.shape[0])
        
        a01_0 = a0_0 - np.min(a0_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3])
        a01_1 = np.std(rolling_window(a0_1, mv_sdev_window_1), 1) ** 2
        
        ...
```

First, let us start by analyzing `rolling_window(a0_1, mv_sdev_window_1)`:

**Shape:**

1. `roi` is a 2D array of row pixels ranging from `c1` to `c2` across the full width of the edge image: `roi.shape = (c1:c2, width)`. Since height (`c2 - c1`) = 220 rows and width of the image $(360\times1038)=373680$, `roi.shape = (220, 373680)`.
2. `a0_1` is a 1D array (`axis=0` → the standard deviation is computed down each column). Therefore, `a0_1.shape = (roi.shape[1], ) = (373680, )`. Then, `a0_1.shape[:-1] = ()`, `a0_1.shape[-1] = 373680`, and `window = mv_sdev_window_1 = 1038`. 

$$
shape = () - (373680 - 1038+1,  1038)=(372643, 1038)
$$

1. As a result, `rolling_window(a0_1, 1038)` creates a 2D array with shape `(372643, 1038)`. 

**Strides:**

1. `a0_1` is stored as `float32` (each element uses 4 bytes). Therefore, `a0_1.strides = (4, )`. Then, `a0_1.strides[-1] = 4`.

$$
strides=(4,)+(4,)=(4,4)
$$

1. `strides = (4, 4)` means that the jump in memory to the next window (row) is **4 bytes** (i.e., 1 element), and the jump in memory to the next element (column) within a window is also **4** **bytes** (i.e., 1 element). 
2. Finally, `as_strided(a0_1, shape=shape, strides=strides)` reshapes (without creating a copy of the data—more memory-efficient than `reshape()`) and creates a new view of the array `a0_1`.

---

To illustrate what this would look like, assume an array `a = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]` is stored as `float32`. 

If `shape = (3, 4)` and `strides = (4, 4)`, then `a` would be reshaped and look like this:

```python
>>> as_strided(a, shape = (3, 4), strides = (4, 4))
array([[0, 1, 2, 3],
			 [1, 2, 3, 4],
			 [2, 3, 4, 5]])
```

This is the “sliding window” view of the array `a`.

On the other hand, if `shape = (3, 4)` and `strides = (16, 4)`—the jump in memory to the next window (row) is 16 bytes (4 elements)—then `a` would be reshaped and look like this:

```python
>>> as_strided(a, shape = (3, 4), strides = (16, 4))
array([[0, 1, 2, 3],
			 [4, 5, 6, 7],
			 [8, 9, 10, 11]])
```

---

Finally, `np.std(rolling_window(a0_1, mv_sdev_window_1), 1) ** 2` calculates the standard deviation of the sliding window view of the array `a0_1` and raises it to the power of 2 to find the variance.

### `moving_average(x, w)`

**Compute the average of every window of size `w` in the 1D-array, `x`.**

```python
def moving_average(x, w):
    return np.convolve(x, np.ones(w), 'valid') / w
```

- First, `np.ones(w)` creates an array of length `w` filled with ones (e.g., [1, 1, 1] for `w`=3). This array acts as the smoothing kernel for the convolution; it gives equal weights to neighboring values when calculating the average.
- `np.convolve(x, np.ones(w), 'valid')` slides a window of length `w` over `x` and sums up the elements inside the window.
    - `'valid'` ensures that only points where the kernel fully overlaps with `x` are included.

### `turning_points(array)`

**Find the indices of turning points (local minima and maxima).**

```python
def turning_points(array):
    idx_max, idx_min = [], []
    if (len(array) < 3):
        return idx_min, idx_max

    NEUTRAL, RISING, FALLING = range(3)

    def get_state(a, b):
        if a < b: return RISING
        if a > b: return FALLING
        return NEUTRAL

    ps = get_state(array[0], array[1])
    begin = 1
    for i in range(2, len(array)):
        s = get_state(array[i - 1], array[i])
        if s != NEUTRAL:
            if ps != NEUTRAL and ps != s:
                if s == FALLING:
                    idx_max.append((begin + i - 1) // 2)
                else:
                    idx_min.append((begin + i - 1) // 2)
            begin = i
            ps = s
    return idx_min, idx_max
```

Compare each pair of values (`i` vs. `i-1`) and if `i` > `i-1` or `i` < `i-1`, then record it as a turning point. 

**This function is called inside the `process_bmp()` and `plot_charts()` functions to find local maxima.**

```python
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
```

- Only `idx_max0` and `idx_max1` are used.

### `plot_charts(bmpfile)`

**Process `.bmp` file and display the annotated wafer edge image, chart, and summary table.**

(Calculations are the same for `process_bmp(bmpfile)`—only the outputs are different.)

```python
def plot_charts(bmpfile):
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
```

- `mv_sdev_window_1 = 1038`: one degree corresponds to 1038 columns (or pixels).
- `img_v.shape[1] < (360 * mv_sdev_window_1)` ensures that the edge image is 360-degree wide.

```python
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
        c1 = res + 10
        c2 = res + 230
        roi = img_v[c1:c2, :].astype(np.float32)
```

If the edge image is indeed 360-degree wide, the code above locates the wafer edge position and defines the range of interest `roi` on the edge surface (refer back to the `find_nonblack(npy1d, threshold)` function).

```python
        a0_0 = np.max(roi, axis=0) - np.min(roi, axis=0)
        a0_1 = np.std(roi, axis=0)
        x = np.arange(0, a0_1.shape[0])
        
        a01_0 = a0_0 - np.min(a0_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3])
        a01_1 = np.std(rolling_window(a0_1, mv_sdev_window_1), 1) ** 2
```

For each column (angle):

- `a0_0`: $Max-Min$ over the rows within the range of interest `roi`; proxy for roughness.
- `a0_1`: standard deviations over the rows within the range of interest `roi`; another proxy for roughness.
- `x`: an evenly spaced index number from 0 up to the number of columns in the image.

Then,

- Raw roughness:
    - **`a01_0`**: roughness amplitude (difference between max brightness and min brightness) ← `a0_0` with baseline correction by subtracting its minimum over 354 degrees (i.e., the lowest roughness value across the wafer edge surface, excluding the first and the last 3 degrees—regions near the notch that may distort the true baseline).

$$
a01_0=a0_0-min(a0_0[1038\times3:1038\times-3])
$$

- Moving average:
    - **`a01_1`**: smoothed roughness variance (moving standard deviation squared) ← the variance of the sliding window view of the array `a0_1` (refer back to the `rolling_window(a, window)` function).

**Step 1. Summary table components:**

```python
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
```

For each column (angle):

- Raw roughness:
    - `a02_0`: raw roughness values over the range $[1038\times3, 1038\times-3]$ (the first and last 3 degrees of data trimmed).
    - `Ra_0` computes the mean absolute value of the trimmed raw roughness values.
- Moving average:
    - `a02_1`: smoothed roughness values over the range $[1038\times3, 1038\times-3]$.
    - `Ra_1` computes the mean absolute value of the trimmed smoothed roughness values.

**Step 2. Finding peaks:**

```python
        # 360 ra
        rpt_360 = []
        for i in range(3, 358):
            a_0 = a01_0[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]
            a_1 = a01_1[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]

            a_0_98 = np.percentile(a_0, 98, axis=0)
            ra_0 = np.mean(a_0_98)
            ra_1 = np.sum(np.abs(a_1)) / a_1.shape[0]
            rpt_360.append([i, ra_0, ra_1])
```

Iterate over 3- to 358-degree positions:

- Raw roughness:
    - `a_0`: extracts the portion of `a01_0` that corresponds to 1 degree → raw roughness values over the 1-degree segment.
    - `a_0_98`: finds the 98th percentile roughness values (`a_0`) in the 1-degree segment.
    - `ra_0`: computes the mean of the 98th percentile roughness values (`a_0_98`).
- Moving average:
    - `a_1`: extracts the portion of `a01_1` that corresponds to 1 degree → smoothed roughness values over the 1-degree segment.
    - `ra_1`: computes the mean absolute value of the smoothed roughness values (`a_1`).
- `rpt_360`: stores the computed values `ra_0` and `ra_1`.

```python
        # Find peaks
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
```

- Raw roughness:
    - `a_360_peaks0`: The `turning_points()` function is used to create a list (`rpt_360_peaks0`) of local maxima of the mean of the 98th percentile roughness values. This list is turned into a 2D array `arr0`, which is then sorted.
- Moving average:
    - `a_360_peaks1`: The `turning_points()` function is used to create a list (`rpt_360_peaks1`) of the local maxima of the mean absolute value of the smoothed roughness values. This list is turned into a 2D array `arr1`, which is then sorted.

**Step 3. Drawing lines:**

```python
        i_start = mv_sdev_window_1 * 3
        i_end = a0_1.shape[0] - mv_sdev_window_1 * 3
        x0 = np.arange(i_start, i_end, dtype=np.int32)
        x2 = x0 + int(mv_sdev_window_1 / 2)

        # Raw
        y0 = (a01_0[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y0 = np.clip((img_v.shape[0] - y0 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        pts_raw = np.stack([x0, y0], axis=1).reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(img_v, [pts_raw], isClosed=False, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)

        # Moving average
        y2 = (a01_1[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y2 = np.clip((img_v.shape[0] - y2 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        pts_mv = np.stack([x2, y2], axis=1).reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(img_v, [pts_mv], isClosed=False, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
```

- `x0`: an evenly spaced array ranging [`i_start` $=1038\times3$, `i_end` $=373680-1038\times3$] (excluding the first and the last 3 degrees), assuming `a0_1.shape[0] = 373680`.
- `x2`: shifted version of `x0` by half a degree, $1038/2=519$ → aligns the moving-average curve so it stays centered.

Then,

- Raw roughness:
    - `y0` takes the roughness amplitude (`a01_0`) within the range [`i_start`, `i_end`] and divide by 100 and multiple by 200. Then, `np.clip(...)` keeps the indices within the image bounds.
    - `pts_raw`: combines the two axes `x0` and `y0`.
    - Finally, `cv2.polylines(...)` draws a white line on `img_v`.
- Moving average:
    - `y2`takes the roughness amplitude (`a01_1`) within the range [`i_start`, `i_end`] and divide by 100 and multiple by 200. Then, `np.clip(...)` keeps the indices within the image bounds.
    - `pts_mv`: combines the two axes `x2` and `y2`.
    - Finally, `cv2.polylines(...)` draws a white line on `img_v`.

**Step 4. Displaying the image:**

```python
    if len(img_v.shape) == 2:
        img_show = cv2.cvtColor(img_v, cv2.COLOR_GRAY2RGB)
    else:
        img_show = cv2.cvtColor(img_v, cv2.COLOR_BGR2RGB)
```

To ensure the edge image is displayed in a RGB format, `cv2.COLOR_GRAY2RGB` converts a grayscale format, which has two color channels, and `cv2.COLOR_BGR2RGB` converts a BGR format, which has three color channels, to a RGB format. 

```python
    img_height = 250
    h, w = img_show.shape[:2]
    scale = img_height / float(h)
    scaled_w, scaled_h = int(w * scale), int(img_height)
    img_disp = cv2.resize(img_show, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
```

Resize the image using OpenCV.

```python
    if img_disp.dtype != np.uint8:
        img_disp = np.clip(img_disp, 0, 255).astype(np.uint8)
    img_disp = np.ascontiguousarray(img_disp)
```

- Images in OpenCV must always be stored as 8-bit unassigned integers (`np.uint8`). This ensures that each pixel channel is an integer from 0 to 255.
- `np.ascontiguousarray(img_disp)`: ensures that the array is stored contiguously in memory.

```python
    b64 = None
    
    try:
        ok, buf = cv2.imencode(".png", img_disp, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        if ok:
            b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        b64 = None
```

The code above converts `img_disp` to Base64-encoded PNG so that it can be embedded in HTML.

- `cv2.imencode(".png", img_disp, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])` compresses the image `img_disp` into a PNG format with the compression level set to 3, which is a moderate compression.
- If encoding is successful (`if ok:`),
    - `buf.tobytes()` converts the `uint8` array into a raw byte stream.
    - `base64.b64encode(...)` encodes those bytes into a Base64 ASCII string. Base64 is the standard way to represent binary data (like an image) in text format, which is needed for embedding directly in HTML.
    - `.decode("ascii")` converts the Base64 bytes into a Python string.

```python
    if b64 is not None:
        html = f"""
        <div style="overflow-x:auto; overflow-y:hidden; white-space:nowrap; width:100%; background:#111; ">
            <img src="{b64}"style="display:inline-block; height:{scaled_h}px; image-rendering:auto;" draggable="false" />
        </div>
        """
        components.html(html, height=min(scaled_h + 24, 4000), scrolling=False)
```

At the beginning of this function, the following module is imported:

- `import streamlit.components.v1 as components`: This is a module within the Streamlit library that provides functionalities for creating and embedding custom components within Streamlit applications. Here, it is used to embed HTML content.

- `overflow-x:auto` allows horizontal scrolling.
- `src="{b64}"` is the embedded Base64 PNG image.
- Finally, `components.html(...)` embeds and displays the custom interactive image.

## User Interface

### File Navigation

The shared drive options are limited to `H`, `M`, and `Z` drives — `M` and `Z` drives contain raw data. 

The current code has no conditions for `H` drive as the server currently has no access to the drive. 

```python
drive = [f"{d}:" for d in ["H", "M", "Z"] if os.path.exists(f"{d}:")]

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
    ROOT = os.path.join(selected_drive + os.sep, selected_folder)
    
    if selected_folder == "SPX":
        ebin_folder = os.path.join(ROOT, "EBIN_Photos")
        if os.path.isdir(ebin_folder):
            ROOT = ebin_folder
        else:
            st.stop()
```

If either `M` or `Z` drive is selected, the directory options are limited to `EDL`, `EDU`, and `SPX`. Then, if `SPX` folder is selected, it auto-navigate through `EBIN_Photos` folder as the end of this directory contains `.7z` files, which in turn contain `.bmp` files. 

- `os.sep` normalizes the directory separator (“/”) according to the user’s operating system (for example, “\” for Windows OS).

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

If they exist, then the auto-navigation stops (`break`) and it allows the user to select one or more `.zip` or `.7z` files from the dropdown menu. The loop ends here.

```python
        if len(dirs) == 0:  # if no folders or .zip/.7z files are found
            st.error(f"No .zip or .7z files found under: {current_path}")
            st.stop()

        if len(dirs) == 1: # if 1 folder is found
            only = dirs[0]
            current_path = os.path.join(current_path, only)
        else: # if multiple folders are found
            selected_dir = st.selectbox("Select a folder", dirs, key=f"dir_select_level_{level}", label_visibility="collapsed", index=None, placeholder="Select a folder")
            if not isinstance(selected_dir, str):
                st.stop()

            current_path = os.path.join(current_path, selected_dir)
            level += 1
```

While `.zip` or `.7z` files have not been found,

- If the current directory contains exactly 1 folder `if len(dirs) == 1`, then it automatically proceeds to the folder so that the user does not need to select the single folder.
- If the current directory contains multiple folders `len(dirs) > 1`, then it allows the user to select a folder.

```python
    if selected_zips:
        for p in selected_zips:
            path_selection.markdown(f"`{p}`")

        process_btn = st.button("Process", key="process_selected_zips")

				...

        if process_btn:
            st.session_state["zip_results"] = []
            summaries = []

            for selected_zip in selected_zips:
                with tempfile.TemporaryDirectory(prefix="nss_zip_") as workdir: # temporary working directory
                    outdir = os.path.join(workdir, "outputs") # prepare temporary subfolder "outputs" for storing csv
                    os.makedirs(outdir, exist_ok=True) # ensure that outputs exist

                    bmp_paths = [] # for full file path to .bmp image
                    if selected_zip.lower().endswith("zip"): # if the selected file is a .zip file...
                        with zipfile.ZipFile(selected_zip) as zf: # open .zip file
                            for info in zf.infolist():
                                if info.filename.lower().endswith("bmp"): # if the file name ends with .bmp...
                                    zf.extract(info, workdir) # extract this .bmp to temp working directory
                                    bmp_paths.append(os.path.join(workdir, info.filename)) # add the full file path to the list bmp_paths
                    elif selected_zip.lower().endswith("7z"):
                        with py7zr.SevenZipFile(selected_zip, mode="r") as zf: # open and read .7z file
                            zf.extractall(path=workdir) # extract all files to the temporary working directory (.7z lacks a simple per-file iteration pre-extract)
                        for root, _, files in os.walk(workdir):
                            for f in files: # iterate through each file in the temporary working directory
                                if f.lower().endswith("bmp"):
                                    bmp_paths.append(os.path.join(root, f)) # add the full file path to the list bmp_paths
                    if not bmp_paths:
                        st.error(f"No .bmp files found inside: {os.path.basename(selected_zip)}")
                        continue
```

- First, `TemporaryDirectory(...)` creates a temporary directory on the system to extract zip files without polluting the filesystem.
    - `os.path.join(workdir, "outputs")` creates a path for a temporary subfolder insider the temporary directory and `os.makedirs(outdir, exist_ok=True)` creates the subfolder for later storing summary CSV files.
- If the selected file is a `.zip` file:
    - `ZipFile(selected_zip)` opens the `.zip` file and the `.bmp` file inside is extracted to the temporary working directory.
- If the selected file is a `.7z` file:
    - `SevenZipFile(selected_zip, mode=”r”` opens and reads the `.7z` file, and `extractall(path=workdir)` extracts all files inside to the temporary directory. Then, iterating through each file in the temporary working directory, it finds `.bmp` files.

```python
										...
										
                    cols = ['filename', 'Ra_raw', 'RawQ50', 'RawQ90', 'RawQ99', 'Ra_mv', 'MvQ50', 'MvQ90', 'MvQ99']
                    df = pd.DataFrame(rows, columns=cols)
                    df['filename'] = f"{os.path.basename(selected_zip)}\\" + df['filename'].apply(os.path.basename)
                    summaries.append(df.copy())

                    st.dataframe(df, use_container_width=True, hide_index=True)
```

- `summaries.append(df.copy())` appends a copy of each selected zip’s data frame.
- Later, in the code below, `summaries_df = pd.concat(summaries, ignore_index=True)` concatenates the data frames, which is either:
    - Displayed in Streamlit (`st.dataframe(summaries_df, use_container_width=True, hide_index=True)`) or
    - Converted to a downloadable CSV file (`summaries_csv = summaries_df.to_csv(index=False).encode("utf-8")`).

```python
                    outputs = []  # for collecting generated outputs
                    for bmp in bmp_paths:
                        basename = os.path.splitext(os.path.basename(bmp))[0] # extract filename
                        folder = os.path.dirname(bmp) # get the folder path of the .bmp file
                        summary_csv = os.path.join(outdir, f"{basename}_nss_summary.csv")
                        df.to_csv(summary_csv, index=False)
                        annotated_img = os.path.join(folder, f"{basename}.png")
                        chart_jpg = os.path.join(folder, f"{basename}_360chart.jpg")
                        if os.path.exists(summary_csv):
                            outputs.append(summary_csv)
                        if os.path.exists(annotated_img): # if the annotated image exists...
                            outputs.append(annotated_img) # add the annotated image to the list of outputs
                        if os.path.exists(chart_jpg): # if the chart image exists...
                            outputs.append(chart_jpg) # add the chart image to the list outputs

                    # Bundle all generated outputs into a downloadable .zip
                    zip_file = BytesIO() # create a BytesIO object to store the zip file
                    with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        for b in outputs: # iterate through each file in the list outputs
                            zf.write(b, arcname=os.path.basename(b))  # write the file to the zip file
                    zip_file.seek(0)

                    st.session_state["zip_results"].append({"name": f"{basename}.zip", "data": zip_file.getvalue()})
                st.markdown("---")

            if summaries:
                summaries_df = pd.concat(summaries, ignore_index=True)
                st.subheader("Summary")
                st.dataframe(summaries_df, use_container_width=True, hide_index=True)
                summaries_csv = summaries_df.to_csv(index=False).encode("utf-8")
            else:
                summaries_csv = None

            st.markdown("---")

            if st.session_state.get("zip_results"):
                master_zip = BytesIO()
                with zipfile.ZipFile(master_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for item in st.session_state["zip_results"]:
                        zf.writestr(item["name"], item["data"])
                    if summaries_csv is not None:
                        zf.writestr("nss_summary_stats.csv", summaries_csv)
                master_zip.seek(0)
                st.success("Done processing. The outputs are ready for download.")
                st.download_button(
                    label="Download",
                    data=master_zip.getvalue(),
                    file_name="nss_outputs.zip",
                    mime="application/zip",
                    key="download_all_outputs_zip"
                )
                st.caption("A .zip file containing all the outputs will be downloaded to the Downloads folder.")
```
