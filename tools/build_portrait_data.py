import os
import json
import math
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMG_PATH = os.path.join(BASE_DIR, 'image', 'darling.jpg')
SCRATCH_DIR = os.path.join(BASE_DIR, 'output')
OUT_JS = os.path.join(BASE_DIR, 'portrait-data.js')

os.makedirs(SCRATCH_DIR, exist_ok=True)

# Respect user's manual crop (1070x1456 -> 735x1000, preserving exact aspect ratio)
W, H = 735, 1000

# Grid chosen so CW / CH ≈ 0.75 (matches monospace glyph aspect ratio)
COLS = 210
ROWS = 214
CW = W / COLS
CH = H / ROWS

# Region IDs (must match wallpaper.js)
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d


# Polygons traced from the manually cropped image (735x1000 space)
FACE_POLY = [
    (380, 260), (410, 264), (436, 282), (454, 305), (465, 336),
    (466, 370), (456, 400), (436, 424), (410, 438), (384, 434),
    (360, 416), (342, 392), (324, 366), (320, 342), (330, 314),
    (350, 284)
]

WAIST_HAND_POLY = [
    (265, 855), (340, 850), (378, 868), (375, 922), (328, 962), (285, 962), (262, 916)
]

# Hair curls draping onto neck/collarbone and overlapping left shoulder
HAIR_CASCADE_POLY = [
    (315, 200), (435, 202), (495, 260), (528, 360), (532, 478),
    (472, 520), (380, 525), (325, 520), (275, 598), (195, 608),
    (145, 505), (185, 385), (252, 265)
]

# Body polygons (neck, burgundy lace top, pink jacket sleeves, jeans)
BODY_POLY = [
    (362, 428), (456, 428), (552, 470), (620, 532), (662, 592),
    (718, 635), (735, 745), (735, 920), (555, 956), (556, 1000),
    (238, 1000), (242, 862), (150, 855), (60, 840), (0, 815),
    (0, 690), (190, 628), (272, 588), (330, 502)
]

# Eye definitions (almond apertures) in 735x1000 space
EYE_L = {
    'cx': 354.0,
    'cy': 345.0,
    'rx': 18.0,
    'ry': 8.5,
    'tilt': -0.32,
}
EYE_R = {
    'cx': 421.5,
    'cy': 331.0,
    'rx': 18.5,
    'ry': 8.5,
    'tilt': -0.33,
}


def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None


def build_foreground_mask(rgb_full):
    """Segment the portrait subject cleanly from sky, cliff, trees, and bridge."""
    bgr = cv2.cvtColor(rgb_full, cv2.COLOR_RGB2BGR)
    mask = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)

    # Definite background
    mask[:188, :] = cv2.GC_BGD
    mask[:590, :120] = cv2.GC_BGD
    # Top-right sky/trees/bridge above shoulder & right jacket
    cv2.fillPoly(mask, [np.array([
        [525, 180], [735, 180], [735, 735], [685, 650],
        [650, 588], [605, 480], [535, 435]
    ], dtype=np.int32)], cv2.GC_BGD)
    # Left pipe railing & cliff strip above left pink sleeve
    cv2.fillPoly(mask, [np.array([
        [0, 580], [205, 580], [192, 642], [115, 692], [45, 704], [0, 692]
    ], dtype=np.int32)], cv2.GC_BGD)
    # Bottom-left fence mesh under left sleeve
    cv2.fillPoly(mask, [np.array([
        [0, 818], [60, 842], [150, 858], [234, 864], [238, 1000], [0, 1000]
    ], dtype=np.int32)], cv2.GC_BGD)
    # Bottom-right walkway below right jacket
    cv2.fillPoly(mask, [np.array([
        [555, 954], [735, 926], [735, 1000], [555, 1000]
    ], dtype=np.int32)], cv2.GC_BGD)

    # Definite foreground
    cv2.fillPoly(mask, [np.array([
        [345, 250], [430, 250], [462, 340], [450, 425], [375, 435], [332, 365]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [290, 505], [555, 485], [620, 565], [530, 840], [280, 840]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [250, 870], [530, 900], [545, 1000], [242, 1000]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [390, 830], [635, 625], [715, 648], [728, 895], [520, 938], [390, 885]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [4, 712], [115, 698], [202, 648], [275, 648], [275, 815], [150, 845], [55, 830], [4, 795]
    ], dtype=np.int32)], cv2.GC_FGD)

    # Probable foreground (hair cascade)
    cv2.fillPoly(mask, [np.array([
        [140, 455], [300, 210], [465, 205], [528, 340],
        [528, 490], [280, 610], [175, 558]
    ], dtype=np.int32)], cv2.GC_PR_FGD)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, None, bgd_model, fgd_model, 6, cv2.GC_INIT_WITH_MASK)

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Remove tiny blue-sky pockets near crown hair
    r_ch = rgb_full[:, :, 0].astype(np.int16)
    b_ch = rgb_full[:, :, 2].astype(np.int16)
    sky_fringe = (b_ch - r_ch > 35) & (b_ch > 135)
    fg[sky_fringe] = 0

    # Keep main connected subject component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    clean_fg = np.zeros_like(fg)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] > 800:
            clean_fg[labels == lbl] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_fg = cv2.morphologyEx(clean_fg, cv2.MORPH_CLOSE, kernel)

    return clean_fg


# Load and prepare image (735x1000)
orig_img = Image.open(IMG_PATH).convert('RGB')
resized_img = orig_img.resize((W, H), Image.Resampling.LANCZOS)
rgb_arr = np.array(resized_img)
fg_mask = build_foreground_mask(rgb_arr)

gray_img = resized_img.convert('L')
smooth_img = gray_img.filter(ImageFilter.GaussianBlur(radius=1.3))
raw_arr = np.array(gray_img, dtype=np.float32)
sm_arr = np.array(smooth_img, dtype=np.float32)

clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
clahe_arr = clahe.apply(raw_arr.astype(np.uint8)).astype(np.float32)
detail_arr = raw_arr - cv2.GaussianBlur(raw_arr, (0, 0), 2.4)

RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = Image.fromarray(rgb_arr.copy())
mdraw = ImageDraw.Draw(mask_img)

prev_w = 1000
prev_h = int(round(prev_w * H / W))
prev = Image.new('RGB', (prev_w, prev_h), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
try:
    font = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', max(5, int(prev_h / ROWS * 1.12)))
except Exception:
    font = ImageFont.load_default()
sx_p, sy_p = prev_w / COLS, prev_h / ROWS

region_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        fg_cov = fg_mask[y0:y1, x0:x1].mean() / 255.0

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_clahe = clahe_arr[y0:y1, x0:x1].mean()
        val_det = detail_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        raw_v = 0.45 * val_sm + 0.40 * val_raw + 0.15 * val_p90

        el = eye_local_coords(cx, cy, EYE_L)
        er = eye_local_coords(cx, cy, EYE_R)

        if el is not None:
            region = R_EYE_L
            extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
        elif er is not None:
            region = R_EYE_R
            extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
        else:
            if fg_cov < 0.35:
                continue
            extra = {}
            if point_in_poly(cx, cy, FACE_POLY):
                region = R_FACE
            elif point_in_poly(cx, cy, WAIST_HAND_POLY):
                region = R_HAND
            elif point_in_poly(cx, cy, HAIR_CASCADE_POLY) and not point_in_poly(cx, cy, BODY_POLY):
                region = R_HAIR
            elif point_in_poly(cx, cy, HAIR_CASCADE_POLY) and cy < 540 and raw_v < 110:
                region = R_HAIR
            elif point_in_poly(cx, cy, BODY_POLY):
                region = R_BODY
            elif cy < 620:
                region = R_HAIR
            else:
                region = R_BODY

        if region == R_HAIR:
            strand_boost = max(0.0, val_det) * 3.0 + max(0.0, val_clahe - 32.0) * 0.55
            base_h = max(0.0, raw_v - 10.0) / 245.0
            v = 24.0 + (base_h ** 0.62) * 185.0 + strand_boost * 0.85
            v = min(246.0, max(22.0, v)) * min(1.0, fg_cov * 1.35)
            threshold = 16.0
        elif region in (R_EYE_L, R_EYE_R):
            v = min(255.0, max(0.0, (0.72 * val_raw + 0.28 * val_clahe - 8.0) * 1.18))
            threshold = -1.0
        elif region == R_FACE:
            blended = 0.72 * raw_v + 0.28 * val_clahe + val_det * 0.65
            v = min(232.0, max(12.0, (blended - 14.0) * 1.02))
            threshold = 10.0
        elif region == R_HAND:
            blended = 0.62 * raw_v + 0.38 * val_clahe + val_det * 1.1
            v = min(248.0, max(16.0, (blended - 8.0) * 1.08))
            threshold = 12.0
        else:
            blended = 0.50 * raw_v + 0.50 * val_clahe + val_det * 1.25
            v = min(244.0, max(16.0, (blended - 6.0) * 1.04)) * min(1.0, fg_cov * 1.35)
            threshold = 14.0

        if v < threshold:
            continue

        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            w_dist = min(1.0, d_face / 82.0)
            w_vert = min(1.0, max(0.0, (cy - 215.0) / 210.0))
            hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
            if cy > 460:
                hw = min(1.0, hw * 1.18)

            if cy < 295 and 290 < cx < 475:
                hz = 0
                hs = int((cx - 290) / 24) % 8
            elif cx <= 375:
                hz = 3 if cy > 500 else 1
                wave_shift = math.sin(cy * 0.016) * 24.0
                hs = int(((cx + wave_shift) - 145) / 26.0) % 10
            else:
                hz = 4 if cy > 435 else 2
                wave_shift = math.sin(cy * 0.018 + 1.2) * 18.0
                hs = (10 + int(((cx - 420) + wave_shift) / 22.0)) % 16

            outer_c = max(0, c - 2) if cx < 390 else min(COLS - 1, c + 2)
            ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
            is_edge = 1 if fg_mask[y0:y1, ox0:ox1].mean() < 60 and cy > 235 else 0
            extra['edge'] = is_edge

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.92 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (46 + v * 0.82)))

        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
        region_counts[region] += 1

        if idx > 0:
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

        colors = {
            R_HAIR: (40, 140, 255) if hz in (0, 1, 2) else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BINDI: (255, 40, 80),
            R_HAND: (230, 110, 255),
            R_BODY: (190, 190, 190),
        }
        col_rgb = colors[region]
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 2, y0 + 3], fill=col_rgb)

prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

face_cx = 392.0
face_cy = 352.0
payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [face_cx / W, face_cy / H],
    'faceBox': {
        'w': 370 / W,
        'h': 320 / H,
    },
    'subjectCenterX': 375 / W,
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

with open(OUT_JS, 'w') as f:
    f.write('// Auto-generated Living ASCII Portrait data\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
