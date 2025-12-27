import pathlib
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import phik  # noqa: F401
import numpy as np

st.set_page_config(page_title="Car Price Demo", layout="wide")


@st.cache_resource
def load_artifacts():
    art_path = pathlib.Path(__file__).parent / "model.pkl"
    if not art_path.exists():
        st.error("model.pkl не найден рядом с app.py")
        st.stop()
    obj = joblib.load(art_path)
    pipeline = obj["pipeline"]
    feature_names = obj.get("feature_names")
    sample_data = obj.get("sample_data")
    num_cols = obj.get("num_cols", [])
    cat_cols = obj.get("cat_cols", [])
    return pipeline, feature_names, sample_data, num_cols, cat_cols


def render_eda(sample_data: pd.DataFrame | None):
    st.subheader("EDA")
    if sample_data is None:
        st.info("Добавьте sample_data в pickle для EDA.")
        return
    col = st.selectbox("Признак", sample_data.columns)
    fig = px.histogram(sample_data, x=col)
    st.plotly_chart(fig, use_container_width=True)
    if sample_data[col].dtype != "object":
        fig2 = px.box(sample_data, y=col)
        st.plotly_chart(fig2, use_container_width=True)


def render_phik(sample_data: pd.DataFrame | None, num_cols):
    st.subheader("Phi_K корреляции")
    if sample_data is None:
        st.info("Добавьте sample_data в pickle для phi_k.")
        return
    try:
        phi_k = sample_data.phik_matrix(interval_cols=list(num_cols))
    except Exception as exc:  # pragma: no cover
        st.error(f"Не удалось посчитать phi_k: {exc}")
        return
    fig = px.imshow(
        phi_k,
        color_continuous_scale="RdBu",
        origin="lower",
        text_auto=".2f"
    )
    fig.update_layout(height=700)
    st.plotly_chart(fig, use_container_width=True)


def render_csv_predict(pipeline):
    st.subheader("Прогноз по CSV")
    file = st.file_uploader("Загрузите CSV с признаками", type=["csv"])
    if not file:
        st.write("CSV не загружен.")
        return
    df = pd.read_csv(file)
    preds = pipeline.predict(df)
    out = df.copy()
    out["prediction"] = preds
    st.dataframe(out)
    st.download_button("Скачать с предсказаниями", out.to_csv(index=False), "predictions.csv")


def render_manual_predict(pipeline, num_cols, cat_cols, sample_data: pd.DataFrame | None):
    st.subheader("Прогноз вручную")
    with st.form("manual"):
        row = {}
        for c in num_cols:
            row[c] = st.number_input(c, value=0.0)
        for c in cat_cols:
            opts = []
            if sample_data is not None and c in sample_data.columns:
                opts = list(sample_data[c].dropna().unique())
            row[c] = st.selectbox(c, opts) if opts else st.text_input(c, "")
        submitted = st.form_submit_button("Предсказать")
        if submitted:
            df_single = pd.DataFrame([row])
            pred_single = pipeline.predict(df_single)[0]
            st.metric("Предсказание", f"{pred_single:,.0f}")


def render_weights(pipeline, feature_names):
    st.subheader("Веса модели")
    model = pipeline[-1]
    base = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    if not hasattr(base, "coef_") or feature_names is None:
        st.info("Коэффициенты недоступны.")
        return
    df = pd.DataFrame({"feature": feature_names, "coef": base.coef_})
    df["abs"] = df["coef"].abs()
    df = df.sort_values("abs", ascending=True).tail(100)  # топ 100 по модулю
    fig = px.bar(
        df,
        x="coef",
        y="feature",
        color="coef",
        color_continuous_scale="RdBu",
        orientation="h",
    )
    st.plotly_chart(fig, use_container_width=True)


pipeline, feature_names, sample_data, num_cols, cat_cols = load_artifacts()

st.title("Car Price Prediction")

render_eda(sample_data)
render_phik(sample_data, num_cols)
render_csv_predict(pipeline)
render_manual_predict(pipeline, num_cols, cat_cols, sample_data)
render_weights(pipeline, feature_names)

