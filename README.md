# Stereo Disparity & 3D Depth Reconstruction

Classical OpenCV & NumPy stereo vision pipeline built without `opencv-contrib-python`. Compares local block matching (`cv2.StereoBM`) against semi-global matching (`cv2.StereoSGBM`), performs explicit left-right consistency (LRC) filtering via horizontally flipped right-to-left matching, fills occluded pixels with vectorized scanline background propagation plus `5×5` median smoothing, and projects the resulting disparity into a colorized top-down `X–Z` bird's-eye point cloud. Also supports optional uncalibrated rectification (`SIFT` + `RANSAC F` + `cv2.stereoRectifyUncalibrated`) and Middlebury 2014 `calib.txt` / `disp0.pfm` ground-truth evaluation. Built for CSE381 at MSA University.

![Stereo depth 3x3 diagnostic panel showing rectified input, StereoBM, SGBM-3WAY, LRC mask, filled disparity, histogram, and top-down X-Z point cloud](demo.jpg)

## Pipeline
1. **Matching:** Runs `cv2.StereoBM` (grayscale, `blockSize=15`) vs. `cv2.StereoSGBM` (color, `blockSize=5`, `P1=8*c*b²`, `P2=32*c*b²`, default `MODE_SGBM_3WAY`) with `numDisparities=96` on pre-rectified pairs.
2. **Left-right consistency (LRC):** Computes right-to-left disparity by flipping both views horizontally and swapping inputs, keeping pixels where `|d_L(x, y) - d_R(x - d_L, y)| <= 1.5 px`.
3. **Occlusion filling:** Propagates `min(nearest left valid, nearest right valid)` across each scanline and applies a `5×5` median blur strictly to filled holes.
4. **3D projection:** Triangulates `Z = (baseline * f) / (d + doffs)` and renders a depth-sorted top-down `X–Z` point cloud directly in OpenCV (using relative units `u` when `calib.txt` is omitted).

## Results (`Aloe` Rectified Stereo Pair)

| Stage / Metric | Panel Value |
| :--- | :--- |
| Input / evaluated resolution | `1282 × 1110` px → `640 × 554` px (`numDisparities = 96`) |
| SGBM mode | `MODE_SGBM_3WAY` (3-directional) |
| StereoBM coverage | `64%` |
| SGBM-3WAY coverage | `75%` (`+11` percentage points over StereoBM) |
| LRC agreement (`tol = 1.5 px`) | `85.5%` kept (`85%` rounded on Tile 7) |
| LRC + Fill coverage | `100%` |
| Disparity plot range (`SGBM+Fill`) | `0` – `70 px` |
| Top-down `X–Z` Z-axis ticks | `7.4u` · `14.5u` · `21.8u` · `28.9u` (relative units; no `calib.txt`) |
| Runtime (`StereoBM` / `SGBM L+R`) | `[paste from Colab]` s / `[paste from Colab]` s |

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/stereo-depth-reconstruction.git](https://github.com/MohamedAshraf760/stereo-depth-reconstruction.git)
cd stereo-depth-reconstruction
pip install -r requirements.txt
python stereo_depth.py --aloe
```
Run on your own stereo pair (add `--rectify` for uncalibrated handheld pairs, or `--calib` and `--gt-pfm` for Middlebury 2014 metric depth and MAE/RMSE/bad-pixel scoring):
```bash
python stereo_depth.py --left left.png --right right.png --rectify --sgbm-mode 3WAY --num-disp 96
```
Outputs written to `outputs/`: `*_panel.jpg` and `*_disparity.jpg`.

## What I learned & limitations
Even on a rectified, well-textured scene like `Aloe`, semi-global cost aggregation (`SGBM-3WAY`) increased valid coverage from `64%` to `75%` and eliminated much of the leaf-edge fragmentation produced by local `StereoBM`. Running the flipped right-to-left matcher exposed an instructive boundary artifact in the LRC mask: while the left teal strip shows the expected left-to-right `numDisparities` blind zone, the right-to-left matcher's blind zone lands on the *right* edge of `disp_r` after flipping back — causing `lrc_filter` to reject the right strip (red) and forcing the scanline filler (`min(left_valid, right_valid)`) to propagate foreground orange/yellow leaf disparities horizontally across the right border. Skipping LRC rejection inside `disp_r`'s blind zone (or padding input borders) would eliminate those horizontal streaks.

## Dataset attribution
The `aloeL.jpg` / `aloeR.jpg` sample pair comes from the Middlebury 2006 Stereo datasets (redistributed in OpenCV's `samples/data/`). Middlebury references for the 2005–2006 datasets:
* H. Hirschmüller and D. Scharstein, *"Evaluation of cost functions for stereo matching,"* IEEE CVPR 2007.
* D. Scharstein and C. Pal, *"Learning conditional random fields for stereo,"* IEEE CVPR 2007.

## Built with
Python · OpenCV · NumPy

## License
MIT
