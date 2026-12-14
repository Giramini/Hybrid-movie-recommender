from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.npz"

EXAMPLES = {
    "Hoạt hình": ["Shrek Forever After (2010)", "Tangled (2010)", "How to Train Your Dragon (2010)"],
    "Siêu anh hùng": ["Iron Man 2 (2010)", "Avengers: Infinity War (2018)", "Avengers: Endgame (2019)"],
    "Kinh dị": ["Insidious (2011)", "Mama (2013)", "Evil Dead (2013)"],
    "Giật gân": ["Inception (2010)", "Shutter Island (2010)", "Black Swan (2010)"],
}


@st.cache_resource
def load_model():
    d = np.load(MODEL_PATH)
    return d["vectors"].astype(np.float32), d["titles"].tolist(), d["genres"].tolist(), d["cold"]


def recommend(liked_idx, vectors, cold, only_cold, n):
    # Giống recommend_cold_start trong notebook: cộng vector rồi tính cosine similarity
    profile = vectors[liked_idx].sum(axis=0)
    profile /= np.linalg.norm(profile) + 1e-8
    scores = (vectors @ profile) / (np.linalg.norm(vectors, axis=1) + 1e-8)
    if only_cold:
        scores[~cold] = -np.inf
    scores[liked_idx] = -np.inf
    top = np.argsort(-scores)[:n]
    return [(i, scores[i]) for i in top if np.isfinite(scores[i])]


st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬")
st.title("🎬 Hybrid Movie Recommender")

if not MODEL_PATH.exists():
    st.error("Chưa có app/model.npz. Hãy chạy cell xuất mô hình trong notebook trước.")
    st.stop()

vectors, titles, genres, cold = load_model()
index = {t: i for i, t in enumerate(titles)}


def use_example(name):
    st.session_state.liked = [t for t in EXAMPLES[name] if t in index]


st.write("Chọn nhanh một ví dụ:")
for col, name in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(name, on_click=use_example, args=(name,), width="stretch")

liked = st.multiselect("Hoặc tự chọn phim bạn thích", titles, key="liked")
n = st.slider("Số phim gợi ý", 5, 20, 10)
only_cold = st.checkbox("Chỉ gợi ý phim cold-start (chưa có tương tác)", value=True)

if liked:
    results = recommend([index[t] for t in liked], vectors, cold, only_cold, n)
    rows = [{"Phim": titles[i], "Thể loại": genres[i], "Độ tương đồng": round(float(s), 3)} for i, s in results]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.info("Chọn ít nhất 1 phim để nhận gợi ý.")
