import numpy as np
import cv2
import matplotlib.pyplot as plt


def show_anns(anns):
    if len(anns) == 0:
        return
    # sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    sorted_anns = anns
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:,:,3] = 0
    masks = np.zeros((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1]))
    for i,ann in enumerate(sorted_anns):
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
        ax.text(ann['point_coords'][0][0], ann['point_coords'][0][1], f'{i}', fontsize=12, color='black')
        masks[m] = 1
    ax.imshow(img)
    
    return masks


import numpy as np
import cv2
import matplotlib.pyplot as plt

def detect_and_extract_circles(
    img: np.ndarray,
    masks: list,
    data_img: np.ndarray = None,
    *,
    mask_area_range=(40, 150),
    contour_area_range=(20, 60),
    approx_eps_frac=0.005,
    max_radius=5,
    draw=True,
    annotate=True,
    fix_radius_to_smallest=True,     # <-- new: use the smallest detected r for all
):
    """
    Detect small roughly circular ROIs from segmentation masks and extract them from an image.
    Returns (circles, overlay_img, tubes_img, rois_list, union_mask) where each circle is (x,y,r).
    """

    # -------- 1) Filter masks and build ROI map via show_anns --------
    min_mask_area, max_mask_area = mask_area_range
    masks_f = [m for m in masks if min_mask_area < m.get('area', 0) < max_mask_area]

    if draw:
        plt.figure()
        plt.imshow(img, cmap='gray')
        plt.axis(False)

    rois_map = show_anns(masks_f)

    # -------- 2) Create a masked image and normalize to uint8 --------
    masked_img = img * rois_map
    max_val = np.max(masked_img) if np.max(masked_img) != 0 else 1
    masked_img = (masked_img / max_val) * 255.0
    masked_img = masked_img.astype(np.uint8)

    # -------- 3) Prepare a 3-channel overlay image --------
    img_c = img.copy()
    img_c = img_c[:, :, np.newaxis] if img_c.ndim == 2 else img_c
    if img_c.shape[2] == 1:
        img_c = np.repeat(img_c, 3, axis=2)

    max_img = np.max(img_c) if np.max(img_c) != 0 else 1
    img_c = (img_c / max_img) * 255.0
    img_c = img_c.astype(np.uint8)

    # -------- 4) Find contours and fit circles --------
    cnts = cv2.findContours(masked_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_KCOS)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]

    min_c_area, max_c_area = contour_area_range
    centers = []
    radii = []
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, approx_eps_frac * peri, True)
        area = cv2.contourArea(c)
        if len(approx) > 2 and (min_c_area < area < max_c_area):
            (x, y), r = cv2.minEnclosingCircle(c)
            if r < max_radius:
                centers.append((float(x), float(y)))
                radii.append(float(r))

    if len(centers) == 0:
        # nothing found → return empty but consistent objects
        h, w = img.shape[:2]
        empty_u8 = ((img / (np.max(img) if np.max(img) != 0 else 1)) * 255).astype(np.uint8)
        empty_u8 = empty_u8[:, :, None] if empty_u8.ndim == 2 else empty_u8
        if empty_u8.shape[2] == 1:
            empty_u8 = np.repeat(empty_u8, 3, axis=2)
        tubes_img = np.zeros((h, w), np.uint8)
        union_mask = np.zeros((h, w), dtype=int)
        return np.zeros((0, 3), float), empty_u8, tubes_img, [], union_mask

    # -------- 4.1) Fix radius if requested --------
    if fix_radius_to_smallest:
        min_r = max(1, int(np.floor(np.min(radii))))  # integer, ≥1
        fixed_radii = [float(min_r)] * len(centers)
    else:
        fixed_radii = radii

    # Draw overlay with fixed radii
    for (x, y), r in zip(centers, fixed_radii):
        cv2.circle(img_c, (int(round(x)), int(round(y))), int(round(r)), (1, 255, 1), 1)

    circles = np.array([(x, y, r) for (x, y), r in zip(centers, fixed_radii)], dtype=float)

    if draw:
        plt.figure()
        plt.imshow(img_c)
        plt.axis(False)
        print(len(circles))

    # -------- 5) Build composite image with only the circular ROIs --------
    base_img = data_img.copy() if data_img is not None else img.copy()
    base_max = np.max(base_img) if np.max(base_img) != 0 else 1
    base_img_u8 = ((base_img / base_max) * 128).astype(np.uint8)

    tubes_img = np.zeros(base_img_u8.shape[:2], np.uint8)
    rois_list = []
    union_mask = np.zeros(base_img_u8.shape[:2], dtype=int)

    if draw:
        plt.figure()

    for j, (x, y, r) in enumerate(circles):
        xi, yi = int(round(x)), int(round(y))
        ri = max(int(round(r)) - 1, 1)  # small shrink to avoid bleeding
        roi = np.zeros(base_img_u8.shape[:2], np.uint8)
        roi = cv2.circle(roi, (xi, yi), ri, 1, cv2.FILLED) > 0

        tubes_img = cv2.add(tubes_img, (base_img_u8 * roi).astype(np.uint8))
        rois_list.append(roi)
        union_mask += roi.astype(int)

        if draw and annotate:
            plt.annotate(str(j), (xi, yi), color='red', fontsize=12)

    if draw:
        plt.imshow(tubes_img, cmap='gray')
        plt.axis(False)

    return circles, img_c, tubes_img, rois_list, union_mask