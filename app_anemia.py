"""결막 사진 빈혈 선별 프로토타입 (Streamlit)
실행:  streamlit run app_anemia.py
같은 폴더에 app_model.json, unet_conj_resnet34.pt 가 있어야 함
"""
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import anemia_core as core

st.set_page_config(page_title="결막 사진 빈혈 선별 (연구용)", layout="wide")
st.title("결막 사진으로 빈혈 의심 선별")
st.warning("**연구용 프로토타입입니다. 진단이 아닌 참고용이며, 정확한 판단은 혈액검사로 하세요.**")
st.caption("올린 사진은 분석에만 쓰이고 저장되지 않아요. 팀 프로젝트 시연용입니다.")


@st.cache_resource
def load_models():
    model = core.load_decision_model()
    net, device = core.load_unet()
    return model, net, device


try:
    MODEL, NET, DEVICE = load_models()
except FileNotFoundError as e:
    st.error(f"모델 파일이 없어요: {e.filename}\n\n`app_model.json`과 `unet_conj_resnet34.pt`(또는 `unet_conj_resnet34_fp16.pt`)를 이 파일과 같은 폴더에 두세요.")
    st.stop()

with st.sidebar:
    st.header("정보 입력")
    sex = st.radio("성별", ["여성", "남성"], horizontal=True)
    lo, hi = MODEL["quality"]["age_range"]
    age = st.number_input("나이", min_value=15, max_value=100, value=30, step=1)
    if not (lo <= age <= hi):
        st.caption(f"⚠️ 학습 데이터의 나이 범위({lo}~{hi}세)를 벗어나 결과가 덜 정확할 수 있어요.")
    st.divider()
    st.caption(f"판정 기준: {MODEL['label']}")
    st.caption("WHO 기준은 15세 이상 임신하지 않은 성인 기준이에요.")
    st.divider()
    st.subheader("촬영 방법")
    st.markdown("1. 밝은 곳에서 (역광 X)\n2. 아래 눈꺼풀을 손가락으로 당겨\n3. 안쪽 붉은 부분이 잘 보이게\n4. **눈 하나가 화면을 꽉 채우게** 가까이\n5. 멀리서 찍었다면 눈 주변만 잘라서 올리기")

src = st.radio("사진 입력", ["파일 올리기", "카메라로 찍기"], horizontal=True)
file = st.file_uploader("눈 사진 (jpg, png)", type=["jpg", "jpeg", "png"]) if src == "파일 올리기" else st.camera_input("아래 눈꺼풀을 당기고 찍어주세요")

if file is None:
    st.info("사진을 올리면 결과가 나와요.")
    st.stop()

rgb = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
with st.spinner("결막을 찾고 색을 분석하는 중..."):
    res = core.run(rgb, "M" if sex == "남성" else "F", age, MODEL, NET, DEVICE)

c1, c2 = st.columns([1, 1])
with c1:
    st.image(core.overlay(res["image"], res["mask"]), caption=f"분홍 선 = 자동으로 찾은 결막 · 분석 화면: {res['used']}", use_container_width=True)

with c2:
    if res["verdict"] == "retake":
        st.subheader("⚪ 판정 불가 — 다시 찍어주세요")
        for p in res["problems"]:
            st.write("• " + p)
        st.info("💡 **팁**: 이 모델은 확대 장치로 눈에 바짝 붙여 찍은 사진으로 학습했어요. "
                "사진 앱에서 **눈 주변만 잘라서(크롭)** 아래 눈꺼풀 안쪽이 화면 아래쪽에 크게 오게 한 뒤 올려보세요.")
    else:
        if res["verdict"] == "suspect":
            st.subheader("🔴 빈혈 의심")
            st.write("결막이 상대적으로 창백해요. **혈액검사(혈색소)를 받아보시길 권해요.**")
        else:
            st.subheader("🟢 빈혈 의심 낮음")
            st.write("현재 사진에서는 빈혈 의심 신호가 낮아요. 증상이 있으면 혈액검사를 받아보세요.")
        st.metric("모델이 계산한 빈혈 가능성", f"{res['prob'] * 100:.0f}%",
                  help=f"이 값이 {MODEL['threshold'] * 100:.0f}% 이상이면 '의심'으로 판정 (민감도 약 90%가 되도록 정한 기준)")
        st.metric("결막 붉은 정도 (a*)", f"{res['a_mean']:.1f}",
                  help="학습 데이터 217명 중 상대 위치. 낮을수록 창백(덜 붉음)")
        st.progress(min(1.0, max(0.0, res["a_pct"] / 100)), text=f"학습 데이터 중 하위 {res['a_pct']:.0f}% 위치 (낮을수록 창백)")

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
