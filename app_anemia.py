"""결막 사진 빈혈 선별 프로토타입 (Streamlit)
실행:  streamlit run app_anemia.py
같은 폴더에 app_model.json, unet_conj_resnet34.pt(또는 _fp16.pt)가 있어야 함
붙여넣기 기능: pip install streamlit-paste-button (Chrome·Edge, https 또는 localhost에서 동작)
"""
import io
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import anemia_core as core

try:
    from streamlit_paste_button import paste_image_button
    HAS_PASTE = True
except ImportError:                      # pip install streamlit-paste-button
    HAS_PASTE = False

HERE = Path(__file__).parent

st.set_page_config(page_title="결막 사진 빈혈 선별 (연구용)", layout="wide")


@st.cache_resource
def load_models():
    model = core.load_decision_model()
    net, device = core.load_unet()
    return model, net, device


def upscale(img, scale=2):
    return cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_CUBIC)


def overlay_hd(img, mask, scale=2):
    """발표 화면용: 2배 키운 사진 위에 결막 윤곽(분홍)과 옅은 채움"""
    big = upscale(img, scale)
    m = cv2.resize(mask.astype(np.uint8), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST)
    fill = big.copy(); fill[m > 0] = (255, 0, 255)
    out = cv2.addWeighted(big, 0.82, fill, 0.18, 0)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, (255, 0, 255), 4)
    return out


def prob_heatmap(pm, scale=2):
    hm = cv2.applyColorMap((np.clip(pm, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    return upscale(hm, scale)


def png_bytes(rgb):
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="PNG"); return buf.getvalue()


def result_card(res):
    """캡처하기 좋은 판정 카드 (HTML)"""
    if res["verdict"] == "retake":
        color, bg, title = "#7A869A", "#F1F3F6", "⚪ 판정 불가 · 다시 찍어주세요"
        body = "".join(f"<li>{p}</li>" for p in res["problems"])
        body = f"<ul style='margin:8px 0 0 18px;padding:0;font-size:17px;line-height:1.6'>{body}</ul>"
    else:
        sus = res["verdict"] == "suspect"
        color, bg = ("#D93025", "#FDECEA") if sus else ("#188038", "#E6F4EA")
        title = "🔴 빈혈 의심" if sus else "🟢 빈혈 의심 낮음"
        body = (f"<div style='font-size:17px;margin-top:10px;line-height:1.9'>"
                f"빈혈 가능성 <b style='font-size:30px;color:{color}'>{res['prob'] * 100:.0f}%</b>"
                f"<span style='color:#5B6B7F'> (기준 {MODEL['threshold'] * 100:.0f}% 이상이면 의심)</span><br>"
                f"결막 붉은 정도 a* <b style='font-size:22px'>{res['a_mean']:.1f}</b>"
                f"<span style='color:#5B6B7F'> · 학습 데이터 중 하위 {res['a_pct']:.0f}%</span></div>")
    truth = ""
    foot = ("<div style='margin-top:12px;font-size:13px;color:#7A869A'>"
            "연구용 프로토타입 · 진단이 아님 · 정확한 판단은 혈액검사로</div>")
    return (f"<div style='border:2px solid {color};background:{bg};border-radius:14px;padding:20px 22px'>"
            f"<div style='font-size:28px;font-weight:700;color:{color}'>{title}</div>{body}{truth}{foot}</div>")


# ------------------------------------------------------------------ 모델 로드
try:
    MODEL, NET, DEVICE = load_models()
except FileNotFoundError as e:
    st.error(f"모델 파일이 없어요: {e.filename}\n\n`app_model.json`과 `unet_conj_resnet34.pt`(또는 `unet_conj_resnet34_fp16.pt`)를 이 파일과 같은 폴더에 두세요.")
    st.stop()

# ------------------------------------------------------------------ 입력 방식
st.title("결막 사진으로 빈혈 의심 선별")
modes = (["이미지 붙여넣기 (Ctrl+C → 버튼)"] if HAS_PASTE else []) + ["파일 올리기", "카메라로 찍기"]
src = st.radio("사진 입력", modes, horizontal=True)

with st.sidebar:
    present = st.toggle("발표 모드 (캡처용 화면)", value=False,
                        help="안내 문구를 줄이고 결과를 크게 보여줘요. 슬라이드에 캡처해 넣기 좋게.")
    st.header("정보 입력")
    sex = st.radio("성별", ["여성", "남성"], horizontal=True)
    lo, hi = MODEL["quality"]["age_range"]
    age = st.number_input("나이", min_value=15, max_value=100, value=30, step=1)
    if not (lo <= age <= hi):
        st.caption(f"⚠️ 학습 데이터의 나이 범위({lo}~{hi}세)를 벗어나 결과가 덜 정확할 수 있어요.")
    sex_code = "M" if sex == "남성" else "F"
    if not present:
        st.divider()
        st.caption(f"판정 기준: {MODEL['label']}")
        st.caption("WHO 기준은 15세 이상 임신하지 않은 성인 기준이에요.")
        st.divider()
        st.subheader("촬영 방법")
        st.markdown("1. 밝은 곳에서 (역광 X)\n2. 아래 눈꺼풀을 손가락으로 당겨\n3. 안쪽 붉은 부분이 잘 보이게\n"
                    "4. **눈 하나가 화면을 꽉 채우게** 가까이\n5. 멀리서 찍었다면 눈 주변만 잘라서 올리기")

if not present:
    st.warning("**연구용 프로토타입입니다. 진단이 아닌 참고용이며, 정확한 판단은 혈액검사로 하세요.**")
    st.caption("올린 사진은 분석에만 쓰이고 저장되지 않아요. 팀 프로젝트 시연용입니다.")

if src.startswith("이미지 붙여넣기"):
    st.markdown("PPT·카카오톡·웹에서 눈 사진을 **복사(Ctrl+C)** 한 뒤 아래 버튼을 누르세요.")
    pasted = paste_image_button("📋 복사한 이미지 붙여넣기", background_color="#0088F0",
                                hover_background_color="#006BC0", errors="raise")
    file = pasted.image_data if pasted is not None else None
elif src == "파일 올리기":
    file = st.file_uploader("눈 사진 (jpg, png)", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("아래 눈꺼풀을 당기고 찍어주세요")

if file is None:
    st.info("사진을 붙여넣거나 올리면 결과가 나와요.")
    if not HAS_PASTE:
        st.caption("붙여넣기 기능을 쓰려면: `pip install streamlit-paste-button`")
    st.stop()

img = file if isinstance(file, Image.Image) else ImageOps.exif_transpose(Image.open(file))
rgb = np.array(img.convert("RGB"))
with st.spinner("결막을 찾고 색을 분석하는 중..."):
    res = core.run(rgb, sex_code, age, MODEL, NET, DEVICE)

# ------------------------------------------------------------------ 결과 화면 (3칸: 입력 · 검출 · 판정)
ov = overlay_hd(res["image"], res["mask"])
c1, c2, c3 = st.columns([1, 1, 1.25], gap="medium")
with c1:
    st.markdown("**① 입력 사진** (3:4로 맞춘 분석 화면)")
    st.image(upscale(res["image"]), use_container_width=True)
with c2:
    st.markdown("**② U-Net이 찾은 결막** (분홍 윤곽)")
    st.image(ov, use_container_width=True)
    st.caption(f"분석 화면: {res['used']} · 결막 면적 {res['mask'].mean() * 100:.1f}%")
with c3:
    st.markdown("**③ 판정**")
    st.markdown(result_card(res), unsafe_allow_html=True)
    if not present and res["verdict"] == "retake":
        st.info("💡 **팁**: 이 모델은 확대 장치로 눈에 바짝 붙여 찍은 사진으로 학습했어요. "
                "사진 앱에서 **눈 주변만 잘라서(크롭)** 아래 눈꺼풀 안쪽이 화면 아래쪽에 크게 오게 한 뒤 올려보세요.")

# ------------------------------------------------------------------ 처리 과정 (슬라이드용 4단계)
with st.expander("처리 과정 보기 (원본 → 3:4 틀 맞추기 → U-Net 확률 지도 → 결막 검출)", expanded=present):
    p1, p2, p3, p4 = st.columns(4)
    h = 400; thumb = cv2.resize(rgb, (int(rgb.shape[1] * h / rgb.shape[0]), h), interpolation=cv2.INTER_AREA)
    p1.image(thumb, caption="원본 사진", use_container_width=True)
    p2.image(upscale(res["image"]), caption="3:4 · 300×400으로 맞춤", use_container_width=True)
    p3.image(prob_heatmap(res["prob_map"]), caption="U-Net 결막 확률 (밝을수록 결막)", use_container_width=True)
    p4.image(ov, caption="0.5 이상 + 가장 큰 덩어리 → 결막", use_container_width=True)

# ------------------------------------------------------------------ 이미지 저장 (PPT에 바로 붙여넣기)
d1, d2, d3, _ = st.columns([1, 1, 1, 1.25])
name = Path(getattr(file, "name", "pasted")).stem
d1.download_button("결막 검출 이미지 저장", png_bytes(ov), f"{name}_detected.png", "image/png", use_container_width=True)
d2.download_button("분석 화면 저장", png_bytes(upscale(res["image"])), f"{name}_frame.png", "image/png", use_container_width=True)
d3.download_button("확률 지도 저장", png_bytes(prob_heatmap(res["prob_map"])), f"{name}_prob.png", "image/png", use_container_width=True)

if not present:
    with st.expander("이 결과는 얼마나 믿을 수 있나요?"):
        cv = MODEL["cv_performance"]
        st.markdown(f"""
교차검증(학습에 안 쓴 사람으로 시험)에서 이 모델의 성능은 이랬어요.

| | 민감도 (빈혈을 의심으로 잡은 비율) | 특이도 (정상을 정상으로 맞힌 비율) | AUC |
|---|---|---|---|
| 인도 95명 | {cv['sens_India']:.2f} | {cv['spec_India']:.2f} | {cv['AUC_India']:.2f} |
| 이탈리아 122명 | {cv['sens_Italy']:.2f} | {cv['spec_Italy']:.2f} | {cv['AUC_Italy']:.2f} |

- 인도에서는 특이도가 낮아 **정상인 사람도 '의심'으로 나오는 경우가 많아요.**
- 이탈리아 수치는 촬영 묶음 효과가 섞여 실제보다 좋게 나왔을 수 있어요.
- 학습 데이터는 특정 촬영 장치로 찍은 217명뿐이라, 일반 스마트폰 사진에서는 성능이 더 낮을 수 있어요.
""")
