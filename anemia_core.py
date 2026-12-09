"""빈혈 선별 프로토타입의 핵심 로직 (화면과 분리)
사진 → [크기 맞춤] → [U-Net 결막 분할] → [품질 검사] → [색 특징] → [로지스틱 판정]
※ 연구용 프로토타입. 진단용이 아님.
"""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
W0, H0 = 300, 400          # 학습 때 원본 사진 크기 (가로, 세로)
H_IN, W_IN = 384, 288      # U-Net 입력 크기


# ------------------------------------------------------------------ 모델 불러오기
def load_decision_model(path=HERE / "app_model.json"):
    return json.load(open(path, encoding="utf-8"))


def load_unet(path=HERE / "unet_conj_resnet34.pt", device=None):
    import torch
    import segmentation_models_pytorch as smp
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    if not Path(path).exists():                       # 배포용 절반 크기(fp16) 파일도 지원
        path = HERE / "unet_conj_resnet34_fp16.pt"
    state = torch.load(path, map_location=device)
    net.load_state_dict({k: v.float() for k, v in state.items()})
    return net.float().to(device).eval(), device


# ------------------------------------------------------------------ 전처리
def to_training_frame(rgb):
    """세로 3:4 비율로 가운데를 자르고 300×400으로 맞춤 (학습 사진과 같은 틀)"""
    h, w = rgb.shape[:2]
    target = W0 / H0
    if w / h > target:                       # 너무 넓음 → 좌우를 자름
        nw = int(round(h * target)); x0 = (w - nw) // 2; rgb = rgb[:, x0:x0 + nw]
    elif w / h < target:                     # 너무 김 → 위아래를 자름
        nh = int(round(w / target)); y0 = (h - nh) // 2; rgb = rgb[y0:y0 + nh]
    return cv2.resize(rgb, (W0, H0), interpolation=cv2.INTER_AREA)


# 학습 사진에서 결막의 위치·크기 (전문가 마스크 217장의 중앙값)
CONJ_WIDTH_RATIO = 0.86    # 결막 가로폭 / 사진 폭
CONJ_CENTER = (0.47, 0.66) # 결막 중심 (x/폭, y/높이)


def crop_box(rgb, x0, y0, cw):
    """원본에서 (x0, y0)부터 폭 cw, 높이 cw*4/3 상자를 잘라 300×400으로 (사진 밖은 거울 반사로 채움)"""
    ch = cw * H0 / W0
    pad = int(max(cw, ch))
    big = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    xa, ya = int(round(x0)) + pad, int(round(y0)) + pad
    sub = big[ya:ya + int(round(ch)), xa:xa + int(round(cw))]
    return cv2.resize(sub, (W0, H0), interpolation=cv2.INTER_AREA if cw > W0 else cv2.INTER_CUBIC)


def center_frame_box(rgb):
    """to_training_frame과 같은 가운데 3:4 상자 (x0, y0, 폭)"""
    h, w = rgb.shape[:2]
    if w / h > W0 / H0:
        cw = h * W0 / H0; return (w - cw) / 2, 0.0, cw
    cw = float(w); return 0.0, (h - cw * H0 / W0) / 2, cw


def reframe_around(rgb, box, mask300):
    """첫 분석에서 찾은 결막을 학습 사진과 같은 크기·위치가 되게 다시 자름"""
    ys, xs = np.where(mask300 > 0)
    if len(xs) == 0:
        return None
    x0, y0, cw = box; s = cw / W0                                    # 300×400 좌표 → 원본 좌표
    bx0, bx1 = x0 + xs.min() * s, x0 + (xs.max() + 1) * s
    by0, by1 = y0 + ys.min() * s, y0 + (ys.max() + 1) * s
    new_w = (bx1 - bx0) / CONJ_WIDTH_RATIO
    new_h = new_w * H0 / W0
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    nb = (cx - CONJ_CENTER[0] * new_w, cy - CONJ_CENTER[1] * new_h, new_w)
    return crop_box(rgb, *nb), nb


def postprocess(prob, t=0.5):
    """확률 → 마스크: 임계값, 가장 큰 덩어리, 구멍 메우기 (테두리에 닿는 띠도 안전하게)"""
    m = (prob >= t).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    ff = np.pad(m, 1); cv2.floodFill(ff, None, (0, 0), 1)
    return m | (1 - ff[1:-1, 1:-1])


def segment(rgb300, net, device):
    """300×400 RGB → (마스크 0/1, 확률 지도)"""
    import torch
    import torch.nn.functional as Fn
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = torch.tensor(cv2.resize(rgb300, (W_IN, H_IN), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)[None].float().div(255).to(device)
    x = (x - mean) / std
    with torch.no_grad():
        p = (torch.sigmoid(net(x)) + torch.sigmoid(net(torch.flip(x, [3]))).flip(3)) / 2
        p = Fn.interpolate(p, size=(H0, W0), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return postprocess(p), p


# ------------------------------------------------------------------ 색 특징 (학습과 완전히 같은 계산)
def color_feats(px):
    p = px.astype(np.float32)
    R, G, B = p[:, 0] + 1, p[:, 1] + 1, p[:, 2] + 1
    s = R + G + B
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    L, a, b = lab[:, 0] * 100 / 255, lab[:, 1] - 128, lab[:, 2] - 128
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    ei = np.log10(R) - np.log10(G)
    f = {}
    for name, v in [("R", R), ("G", G), ("B", B), ("r", R / s), ("g", G / s), ("b", B / s),
                    ("RG", R / G), ("RB", R / B), ("L", L), ("a", a), ("bb", b), ("S", hsv[:, 1]), ("EI", ei)]:
        f[f"{name}_mean"] = float(v.mean())
    for name, v in [("a", a), ("EI", ei), ("g", G / s)]:
        for q in (10, 25, 50, 75, 90):
            f[f"{name}_p{q}"] = float(np.percentile(v, q))
    f["a_std"] = float(a.std()); f["EI_std"] = float(ei.std())
    f["pale_frac"] = float((ei < np.log10(1.3)).mean())
    return f


def conj_pixels(rgb300, mask):
    me = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    px = rgb300[me > 0]
    return px if len(px) >= 30 else rgb300[mask > 0]


# ------------------------------------------------------------------ 품질 검사
def quality_check(rgb300, mask, prob, model):
    q = model["quality"]; problems = []
    area = float(mask.mean())
    if area < q["area_ratio"][0] * 0.7:
        problems.append("결막이 너무 작게 찍혔거나 찾지 못했어요. 아래 눈꺼풀을 더 당기고 가까이 찍어주세요.")
    elif area > q["area_ratio"][1] * 1.3:
        problems.append("결막 영역이 비정상적으로 크게 잡혔어요. 눈 하나만 화면 가운데에 오게 다시 찍어주세요.")
    blur = float(cv2.Laplacian(cv2.cvtColor(rgb300, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    if blur < q["blur_var_min"] * 0.7:
        problems.append("사진이 흐려요. 초점을 맞추고 흔들리지 않게 다시 찍어주세요.")
    if mask.sum() > 0:
        bright = float(cv2.cvtColor(rgb300, cv2.COLOR_RGB2HSV)[..., 2][mask > 0].mean())
        conf = float(prob[mask > 0].mean())
        if bright < q["conj_brightness"][0] * 0.85:
            problems.append("결막 부분이 너무 어두워요. 밝은 곳이나 플래시를 켜고 찍어주세요.")
        elif bright > q["conj_brightness"][1] * 1.1:
            problems.append("결막 부분이 너무 밝거나 빛이 반사됐어요. 조명을 줄여 다시 찍어주세요.")
        if conf < 0.7:
            problems.append("결막 위치가 불확실해요. 아래 눈꺼풀 안쪽이 잘 보이게 다시 찍어주세요.")
    return problems


# ------------------------------------------------------------------ 판정
def predict(feats, sex, age, model):
    x = np.array([feats[n] for n in model["features"][:-2]] + [1.0 if sex == "M" else 0.0, float(age)])
    z = ((x - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["coef"]) + model["intercept"]
    prob = float(1 / (1 + np.exp(-z)))
    return prob, prob >= model["threshold"]


def a_star_percentile(a_mean, model):
    """학습 데이터 217명 중 결막 붉은 정도가 몇 % 위치인지"""
    pts = np.array(model["a_mean_percentiles"]); qs = np.arange(0, 101, 5)
    return float(np.interp(a_mean, pts, qs))


def run(rgb, sex, age, model, net, device):
    """앱 전체 흐름.
    ① 사진 전체(가운데 3:4)로 결막을 찾음
    ② 찾았는데 작으면 → 학습 사진처럼 결막이 화면 폭의 86%가 되게 자동 확대해서 다시 찾음
    ③ 못 찾았으면 → 아래쪽 가운데를 2단계로 확대해 보며 다시 찾음
    품질 검사를 통과한 첫 결과로 판정"""
    q = model["quality"]; tries = []
    box = center_frame_box(rgb); img = crop_box(rgb, *box)
    mask, pm = segment(img, net, device); tries.append((img, mask, pm, "사진 전체"))
    if mask.sum() > 0 and mask.mean() < q["area_ratio"][0]:
        r = reframe_around(rgb, box, mask)
        if r is not None:
            img2, box2 = r; m2, p2 = segment(img2, net, device); tries.append((img2, m2, p2, "결막 주변 자동 확대"))
            if m2.sum() > 0 and m2.mean() < q["area_ratio"][0]:        # 한 번 더 (아주 작게 찍힌 경우)
                r2 = reframe_around(rgb, box2, m2)
                if r2 is not None:
                    img3, _ = r2; m3, p3 = segment(img3, net, device); tries.append((img3, m3, p3, "결막 주변 자동 확대 (2단계)"))
    elif mask.sum() == 0:
        h, w = rgb.shape[:2]
        for frac in (0.6, 0.4):                                         # 아래쪽 가운데를 확대
            cw = min(w, h * W0 / H0) * frac
            b = (w / 2 - cw / 2, h * 0.6 - cw * H0 / W0 * 0.66, cw)
            im_ = crop_box(rgb, *b); m_, p_ = segment(im_, net, device); tries.append((im_, m_, p_, f"아래쪽 가운데 {int(1 / frac * 10) / 10}배 확대"))
    for img_, m_, p_, how in reversed(tries):                          # 가장 확대한 것부터 품질 검사
        if not quality_check(img_, m_, p_, model):
            img, mask, pm, used = img_, m_, p_, how; break
    else:
        img, mask, pm, used = min(tries, key=lambda t: abs(t[1].mean() - 0.05))
    problems = quality_check(img, mask, pm, model)
    out = {"image": img, "mask": mask, "prob_map": pm, "problems": problems, "used": used, "n_tries": len(tries)}
    if problems:
        out["verdict"] = "retake"; return out
    f = color_feats(conj_pixels(img, mask))
    prob, suspect = predict(f, sex, age, model)
    out.update(verdict="suspect" if suspect else "low", prob=prob, a_mean=f["a_mean"],
               a_pct=a_star_percentile(f["a_mean"], model))
    return out


def overlay(img, mask, color=(255, 0, 255)):
    o = img.copy()
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cs, -1, color, 2)
    return o
