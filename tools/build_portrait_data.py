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

# Working image size: scale 1200x1600 -> 750x1000, then crop dead top sky (y: 140..1000) -> 750x860
FULL_W, FULL_H = 750, 1000
CROP_TOP = 140
W, H = FULL_W, FULL_H - CROP_TOP  # 750 x 860

# Grid chosen so CW / CH ≈ 0.75 (matches monospace glyph aspect ratio)
COLS = 216
ROWS = 186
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


def shift_poly(poly, dy=-CROP_TOP):
    return [(x, y + dy) for (x, y) in poly]


# Polygons traced from coord_grid.png & face_grid.png (in 750x1000 space, shifted by -CROP_TOP)
FACE_POLY = shift_poly([
    (416, 290), (446, 294), (470, 310), (488, 332), (498, 358),
    (500, 392), (492, 418), (474, 442), (448, 456), (422, 454),
    (400, 438), (382, 414), (366, 390), (362, 366), (370, 340),
    (388, 312)
])

LEFT_HAND_POLY = shift_poly([
    (0, 636), (42, 636), (62, 668), (64, 718), (44, 732), (0, 712)
])

WAIST_HAND_POLY = shift_poly([
    (315, 835), (385, 830), (422, 845), (420, 895), (375, 932), (335, 932), (312, 890)
])

# Hair curls draping onto neck/collarbone and overlapping left shoulder
HAIR_CASCADE_POLY = shift_poly([
    (350, 232), (470, 232), (528, 286), (558, 385), (562, 495),
    (505, 535), (415, 540), (365, 535), (318, 608), (242, 616),
    (195, 520), (230, 405), (295, 295)
])

# Body polygons (neck, burgundy lace top, pink jacket sleeves, jeans)
BODY_POLY = shift_poly([
    (398, 446), (492, 446), (582, 486), (645, 542), (680, 600),
    (735, 635), (750, 745), (750, 900), (578, 932), (578, 1000),
    (276, 1000), (288, 845), (205, 838), (105, 818), (32, 775),
    (46, 695), (252, 636), (318, 595), (372, 515)
])

# Eye definitions (almond apertures) from face_grid.png (shifted by -CROP_TOP)
EYE_L = {
    'cx': 398.0,
    'cy': 365.0 - CROP_TOP,
    'rx': 17.5,
    'ry': 8.5,
    'tilt': -0.32,
}
EYE_R = {
    'cx': 457.0,
    'cy': 352.0 - CROP_TOP,
    'rx': 17.5,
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
    mask = np.full((FULL_H, FULL_W), cv2.GC_PR_BGD, dtype=np.uint8)

    # Definite background
    mask[:215, :] = cv2.GC_BGD
    mask[:580, :165] = cv2.GC_BGD
    # Top-right sky/trees/bridge above shoulder & right jacket
    cv2.fillPoly(mask, [np.array([
        [555, 200], [750, 200], [750, 735], [702, 652],
        [655, 595], [600, 480], [565, 450]
    ], dtype=np.int32)], cv2.GC_BGD)
    # Left pipe railing & cliff strip between left hand and left pink sleeve
    cv2.fillPoly(mask, [np.array([
        [62, 580], [255, 580], [242, 650], [175, 686], [115, 704], [62, 702]
    ], dtype=np.int32)], cv2.GC_BGD)
    # Bottom-left fence mesh under left sleeve (hugging underside of pink jacket)
    cv2.fillPoly(mask, [np.array([
        [0, 765], [45, 782], [110, 822], [195, 842], [272, 845], [278, 1000], [0, 1000]
    ], dtype=np.int32)], cv2.GC_BGD)
    # Bottom-right walkway below right jacket
    cv2.fillPoly(mask, [np.array([
        [575, 926], [750, 902], [750, 1000], [575, 1000]
    ], dtype=np.int32)], cv2.GC_BGD)

    # Definite foreground
    cv2.fillPoly(mask, [np.array([
        [385, 275], [465, 275], [495, 360], [485, 445], [415, 455], [375, 390]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [335, 515], [585, 495], [645, 575], [555, 825], [325, 825]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [295, 855], [555, 885], [568, 1000], [285, 1000]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [425, 815], [655, 625], [728, 645], [742, 865], [545, 908], [425, 865]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [45, 712], [175, 692], [252, 645], [315, 645], [315, 795], [195, 828], [105, 808], [45, 768]
    ], dtype=np.int32)], cv2.GC_FGD)
    cv2.fillPoly(mask, [np.array([
        [4, 650], [46, 650], [52, 712], [6, 708]
    ], dtype=np.int32)], cv2.GC_FGD)

    # Probable foreground (hair cascade & hand edge)
    cv2.fillPoly(mask, [np.array([
        [190, 470], [340, 240], [495, 235], [555, 360],
        [555, 505], [320, 620], [220, 570]
    ], dtype=np.int32)], cv2.GC_PR_FGD)
    cv2.fillPoly(mask, [np.array([
        [0, 635], [65, 635], [65, 735], [0, 735]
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

    # Softly close pinholes inside garment/hair while preserving outer silhouette
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_fg = cv2.morphologyEx(clean_fg, cv2.MORPH_CLOSE, kernel)

    return clean_fg[CROP_TOP:, :]


# Load and prepare cropped image (750x860)
orig_img = Image.open(IMG_PATH).convert('RGB')
resized_full = orig_img.resize((FULL_W, FULL_H), Image.Resampling.LANCZOS)
rgb_full = np.array(resized_full)
fg_mask = build_foreground_mask(rgb_full)

cropped_rgb = rgb_full[CROP_TOP:, :, :]
gray_img = Image.fromarray(cropped_rgb).convert('L')
smooth_img = gray_img.filter(ImageFilter.GaussianBlur(radius=1.3))
raw_arr = np.array(gray_img, dtype=np.float32)
sm_arr = np.array(smooth_img, dtype=np.float32)

# Local contrast enhancement (CLAHE) & subtle unsharp detail for crisp facial features & lace/hair strands
clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
clahe_arr = clahe.apply(raw_arr.astype(np.uint8)).astype(np.float32)
detail_arr = raw_arr - cv2.GaussianBlur(raw_arr, (0, 0), 2.4)

# Rich ASCII density ramp matching reference aesthetic
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = Image.fromarray(cropped_rgb.copy())
mdraw = ImageDraw.Draw(mask_img)

# Preview render matching canvas aspect ratio
prev_w = 1050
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

        # Foreground check (always keep eye/face cells)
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
            elif point_in_poly(cx, cy, LEFT_HAND_POLY) or point_in_poly(cx, cy, WAIST_HAND_POLY):
                region = R_HAND
            elif point_in_poly(cx, cy, HAIR_CASCADE_POLY) and not point_in_poly(cx, cy, BODY_POLY):
                region = R_HAIR
            elif point_in_poly(cx, cy, HAIR_CASCADE_POLY) and cy < (555 - CROP_TOP) and raw_v < 110:
                # Dark hair curls overlapping upper burgundy top / neck
                region = R_HAIR
            elif point_in_poly(cx, cy, BODY_POLY):
                region = R_BODY
            elif cy < (630 - CROP_TOP):
                region = R_HAIR
            else:
                region = R_BODY

        # Region-specific tone shaping for clear likeness & ASCII readability on #000000
        if region == R_HAIR:
            # Lift dark hair silhouette while making sunlit strands & waves shine clearly
            strand_boost = max(0.0, val_det) * 3.0 + max(0.0, val_clahe - 32.0) * 0.55
            base_h = max(0.0, raw_v - 10.0) / 245.0
            v = 24.0 + (base_h ** 0.62) * 185.0 + strand_boost * 0.85
            v = min(246.0, max(22.0, v)) * min(1.0, fg_cov * 1.35)
            threshold = 16.0
        elif region in (R_EYE_L, R_EYE_R):
            # Preserve every cell inside the eye socket for smooth blinking & iris tracking
            v = min(255.0, max(0.0, (0.72 * val_raw + 0.28 * val_clahe - 8.0) * 1.18))
            threshold = -1.0
        elif region == R_FACE:
            # Smooth natural skin tone with gentle local contrast for eyebrows, nose & smile
            blended = 0.72 * raw_v + 0.28 * val_clahe + val_det * 0.65
            v = min(232.0, max(12.0, (blended - 14.0) * 1.02))
            threshold = 10.0
        elif region == R_HAND:
            blended = 0.62 * raw_v + 0.38 * val_clahe + val_det * 1.1
            v = min(248.0, max(16.0, (blended - 8.0) * 1.08))
            threshold = 12.0
        else:
            # Body: bring out burgundy lace texture & sherpa folds without blowing out bright pink jacket
            blended = 0.50 * raw_v + 0.50 * val_clahe + val_det * 1.25
            v = min(244.0, max(16.0, (blended - 6.0) * 1.04)) * min(1.0, fg_cov * 1.35)
            threshold = 14.0

        if v < threshold:
            continue

        # Hair metadata: strand ID, zone, and anchor weight (0 near scalp/face, 1 on free-flowing cascade)
        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            w_dist = min(1.0, d_face / 82.0)
            w_vert = min(1.0, max(0.0, (cy - (245.0 - CROP_TOP)) / 210.0))
            hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
            if cy > (480 - CROP_TOP):
                hw = min(1.0, hw * 1.18)

            # Zones: 0=crown, 1=left wind-blown cascade, 2=right cascade, 3=left shoulder strands, 4=right/neck strands
            if cy < (318 - CROP_TOP) and 330 < cx < 515:
                hz = 0
                hs = int((cx - 330) / 24) % 8
            elif cx <= 415:
                if cy > (515 - CROP_TOP):
                    hz = 3
                else:
                    hz = 1
                wave_shift = math.sin(cy * 0.016) * 24.0
                hs = int(((cx + wave_shift) - 190) / 26.0) % 10
            else:
                if cy > (450 - CROP_TOP):
                    hz = 4
                else:
                    hz = 2
                wave_shift = math.sin(cy * 0.018 + 1.2) * 18.0
                hs = (10 + int(((cx - 460) + wave_shift) / 22.0)) % 16

            # Outer edge flag for stray drifting hair characters
            outer_c = max(0, c - 2) if cx < 425 else min(COLS - 1, c + 2)
            ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
            is_edge = 1 if fg_mask[y0:y1, ox0:ox1].mean() < 60 and cy > (260 - CROP_TOP) else 0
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

# Save diagnostic images
prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

# Face & hair crown bounding box in normalized coords for portrait close-up zoom
face_cx = 432.0
face_cy = 374.0 - CROP_TOP
payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [face_cx / W, face_cy / H],
    'faceBox': {
        'w': 365 / W,
        'h': 315 / H,
    },
    'subjectCenterX': 405 / W,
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
