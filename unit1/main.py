import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

IMG_PATH = r"lena.jpg"
SAVE_OUTPUT = True

CANNY_BLUR = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150
HARRIS_BLOCK = 2
HARRIS_KSIZE = 3
HARRIS_K = 0.04
HARRIS_THRESH = 0.01
RANSAC_ITERS = 1000
RANSAC_THRESH = 2.0
MAX_LINES = 2

EFFECTIVE_W = 0.2

def compute_histogram(img):
    colors = ('b', 'g', 'r')
    histograms = []
    for i, color in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        histograms.append(hist)
    return histograms

def plot_histograms(img1, img2, title1='Image 1', title2='Image 2'):
    hist1 = compute_histogram(img1)
    hist2 = compute_histogram(img2)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = ('b', 'g', 'r')
    
    for i, color in enumerate(colors):
        axes[0, 0].plot(hist1[i], color=color)
    axes[0, 0].set_title(f'{title1} Histogram')
    axes[0, 0].set_xlim([0, 256])
    
    for i, color in enumerate(colors):
        axes[0, 1].plot(hist2[i], color=color)
    axes[0, 1].set_title(f'{title2} Histogram')
    axes[0, 1].set_xlim([0, 256])
    
    for i, color in enumerate(colors):
        diff = hist1[i] - hist2[i]
        axes[1, 0].plot(diff, color=color)
    axes[1, 0].set_title('Histogram Difference')
    axes[1, 0].set_xlim([0, 256])
    axes[1, 0].axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    
    for i, color in enumerate(colors):
        diff = np.abs(hist1[i] - hist2[i])
        axes[1, 1].plot(diff, color=color)
    axes[1, 1].set_title('Absolute Histogram Difference')
    axes[1, 1].set_xlim([0, 256])
    
    plt.tight_layout()
    return fig

def process_image(img_path):
    if not Path(img_path).exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to load image: {img_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    img_float = img.astype(np.float32)

    blurred = cv2.GaussianBlur(gray, CANNY_BLUR, 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    canny_overlay = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    canny_overlay = cv2.applyColorMap(canny_overlay, cv2.COLORMAP_JET)
    canny_float = canny_overlay.astype(np.float32)

    gray32 = np.float32(gray)
    dst = cv2.cornerHarris(gray32, HARRIS_BLOCK, HARRIS_KSIZE, HARRIS_K)
    dst = cv2.dilate(dst, None)
    corners = dst > HARRIS_THRESH * dst.max()
    harris_overlay = np.zeros((h, w, 3), dtype=np.uint8)
    harris_overlay[corners] = [0, 0, 255]
    harris_float = harris_overlay.astype(np.float32)

    points = np.column_stack(np.nonzero(edges))
    lines = []
    if len(points) >= 2:
        remaining_points = points.copy()
        for _ in range(MAX_LINES):
            if len(remaining_points) < 2:
                break
            best_line, best_inliers = None, []
            for __ in range(RANSAC_ITERS):
                if len(remaining_points) < 2:
                    break
                idx = np.random.choice(len(remaining_points), 2, replace=False)
                p1, p2 = remaining_points[idx]
                A = p1[1] - p2[1]
                B = p2[0] - p1[0]
                C = p1[0] * p2[1] - p2[0] * p1[1]
                norm = np.sqrt(A**2 + B**2)
                if norm == 0:
                    continue
                A, B, C = A / norm, B / norm, C / norm
                dists = np.abs(A * remaining_points[:, 1] + B * remaining_points[:, 0] + C)
                inliers = np.where(dists < RANSAC_THRESH)[0]
                if len(inliers) > len(best_inliers):
                    best_inliers = inliers
                    best_line = (A, B, C)
            if best_line and len(best_inliers) > 10:
                lines.append(best_line)
                remaining_points = np.delete(remaining_points, best_inliers, axis=0)

    ransac_overlay = np.zeros((h, w, 3), dtype=np.uint8)
    for i, (A, B, C) in enumerate(lines):
        if abs(B) < 1e-6:
            x = int(-C / A)
            pt1, pt2 = (x, 0), (x, h - 1)
        else:
            xs = np.array([0, w - 1])
            ys = (-C - A * xs) / B
            pt1, pt2 = (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1]))
        color = (0, 255 // (i + 1), 0)
        cv2.line(ransac_overlay, pt1, pt2, color, 2)
    ransac_float = ransac_overlay.astype(np.float32)

    e = EFFECTIVE_W
    
    a_only = cv2.addWeighted(img, 1 - e, canny_overlay, e, 0)
    b_only = cv2.addWeighted(img, 1 - e, harris_overlay, e, 0)
    c_only = cv2.addWeighted(img, 1 - e, ransac_overlay, e, 0)

    alpha = 1 - 3 * e
    base_blend = np.clip(alpha * img_float + e * canny_float + e * harris_float + e * ransac_float, 0, 255).astype(np.uint8)

    w_last = e
    w_mid = e / (1 - e)
    w_first = e / (1 - 2 * e)

    temp1 = (1 - w_first) * img_float + w_first * canny_float
    temp2 = (1 - w_mid) * temp1 + w_mid * harris_float
    blend1 = np.clip((1 - w_last) * temp2 + w_last * ransac_float, 0, 255).astype(np.uint8)

    temp3 = (1 - w_first) * img_float + w_first * harris_float
    temp4 = (1 - w_mid) * temp3 + w_mid * ransac_float
    blend2 = np.clip((1 - w_last) * temp4 + w_last * canny_float, 0, 255).astype(np.uint8)

    diff_float = temp2 - temp4
    blend1_float = (1 - w_last) * temp2 + w_last * ransac_float
    blend2_float = (1 - w_last) * temp4 + w_last * canny_float
    diff_float = blend1_float - blend2_float
    max_diff = np.max(np.abs(diff_float))
    mean_diff = np.mean(diff_float)

    diff_min, diff_max = diff_float.min(), diff_float.max()
    if diff_max > diff_min:
        diff_vis = ((diff_float - diff_min) / (diff_max - diff_min) * 255).astype(np.uint8)
    else:
        diff_vis = np.full((h, w, 3), 127, dtype=np.uint8)

    print(f"Case 1 - Max Absolute Difference: {max_diff:.4f}")
    print(f"Case 1 - Mean Difference: {mean_diff:.4f}")

    w_a = e / (1 - e)
    w_b = e
    temp_a = (1 - w_a) * img_float + w_a * canny_float
    ab_blend = np.clip((1 - w_b) * temp_a + w_b * harris_float, 0, 255).astype(np.uint8)
    
    case2_ab_only = ab_blend.copy()

    ab_gray = cv2.cvtColor(ab_blend, cv2.COLOR_BGR2GRAY)
    ab_blur = cv2.GaussianBlur(ab_gray, CANNY_BLUR, 0)
    ab_edges = cv2.Canny(ab_blur, CANNY_LOW, CANNY_HIGH)
    ab_pts = np.column_stack(np.nonzero(ab_edges))
    ab_lines = []
    if len(ab_pts) >= 2:
        rem_pts = ab_pts.copy()
        for _ in range(MAX_LINES):
            if len(rem_pts) < 2:
                break
            best_l, best_i = None, []
            for __ in range(RANSAC_ITERS):
                if len(rem_pts) < 2:
                    break
                idx = np.random.choice(len(rem_pts), 2, replace=False)
                p1, p2 = rem_pts[idx]
                A = p1[1] - p2[1]
                B = p2[0] - p1[0]
                C = p1[0] * p2[1] - p2[0] * p1[1]
                norm = np.sqrt(A**2 + B**2)
                if norm == 0:
                    continue
                A, B, C = A / norm, B / norm, C / norm
                dists = np.abs(A * rem_pts[:, 1] + B * rem_pts[:, 0] + C)
                inliers = np.where(dists < RANSAC_THRESH)[0]
                if len(inliers) > len(best_i):
                    best_i = inliers
                    best_l = (A, B, C)
            if best_l and len(best_i) > 10:
                ab_lines.append(best_l)
                rem_pts = np.delete(rem_pts, best_i, axis=0)

    ab_ransac = np.zeros((h, w, 3), dtype=np.uint8)
    for i, (A, B, C) in enumerate(ab_lines):
        if abs(B) < 1e-6:
            x = int(-C / A)
            pt1, pt2 = (x, 0), (x, h - 1)
        else:
            xs = np.array([0, w - 1])
            ys = (-C - A * xs) / B
            pt1, pt2 = (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1]))
        color = (0, 255 // (i + 1), 0)
        cv2.line(ab_ransac, pt1, pt2, color, 2)

    final_case2 = cv2.addWeighted(ab_blend, 1 - e, ab_ransac, e, 0)

    black_bg = np.zeros((h, w, 3), dtype=np.uint8)
    pure_h = black_bg.copy()
    pure_h[corners] = [0, 0, 255]
    pure_r = black_bg.copy()
    for i, (A, B, C) in enumerate(lines):
        if abs(B) < 1e-6:
            x = int(-C / A)
            pt1, pt2 = (x, 0), (x, h - 1)
        else:
            xs = np.array([0, w - 1])
            ys = (-C - A * xs) / B
            pt1, pt2 = (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1]))
        color = (0, 255 // (i + 1), 0)
        cv2.line(pure_r, pt1, pt2, color, 2)

    canny_white = np.zeros_like(canny_overlay)
    canny_white[edges > 0] = [255, 255, 255]
    no_bg = cv2.addWeighted(black_bg, 1 - 0.6, canny_white, 0.6, 0)
    no_bg = cv2.addWeighted(no_bg, 1 - 0.3, pure_h, 0.3, 0)
    no_bg = cv2.addWeighted(no_bg, 1 - 0.4, pure_r, 0.4, 0)

    outputs = {
        'base': base_blend,
        'blend1': blend1,
        'blend2': blend2,
        'diff': diff_vis,
        'case2': final_case2,
        'a_only': a_only,
        'b_only': b_only,
        'c_only': c_only,
        'case2_ab': case2_ab_only
    }

    return outputs, no_bg

results, no_bg_img = process_image(IMG_PATH)

cv2.imshow('1. a: Canny on Original', results['a_only'])
cv2.imshow('2. b: Harris on Original', results['b_only'])
cv2.imshow('3. c: RANSAC on Original', results['c_only'])

cv2.imshow('4. Base Blend', results['base'])
cv2.imshow('5. (a+b)+c', results['blend1'])
cv2.imshow('6. a+(b+c)', results['blend2'])
cv2.imshow('7. Difference', results['diff'])

cv2.imshow('8. Case 2: (a+b)', results['case2_ab'])
cv2.imshow('9. Case 2: (a+b)+c', results['case2'])
cv2.imshow('10. No Background', no_bg_img)

print("Generating histograms...")
fig = plot_histograms(results['blend1'], results['blend2'], 
                      title1='(a+b)+c', title2='a+(b+c)')
plt.savefig(f"{Path(IMG_PATH).stem}_histogram_comparison.png", dpi=150, bbox_inches='tight')
print(f"Histogram saved as {Path(IMG_PATH).stem}_histogram_comparison.png")
plt.show(block=True)

print("Press any key in OpenCV windows to close...")
cv2.waitKey(0)
cv2.destroyAllWindows()
plt.close('all')

if SAVE_OUTPUT:
    safe_name = Path(IMG_PATH).stem
    cv2.imwrite(f'{safe_name}_base.jpg', results['base'])
    cv2.imwrite(f'{safe_name}_blend1.jpg', results['blend1'])
    cv2.imwrite(f'{safe_name}_blend2.jpg', results['blend2'])
    cv2.imwrite(f'{safe_name}_diff.jpg', results['diff'])
    cv2.imwrite(f'{safe_name}_case2_ab.jpg', results['case2_ab'])
    cv2.imwrite(f'{safe_name}_case2_final.jpg', results['case2'])
    cv2.imwrite(f'{safe_name}_a_canny.jpg', results['a_only'])
    cv2.imwrite(f'{safe_name}_b_harris.jpg', results['b_only'])
    cv2.imwrite(f'{safe_name}_c_ransac.jpg', results['c_only'])
    cv2.imwrite(f'{safe_name}_no_bg.jpg', no_bg_img)
    print("All images saved.")