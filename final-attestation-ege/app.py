"""Веб-приложение для анализа прогноза среднего балла бюджетного приёма."""

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
FEATURES = [
    "ege_mean_2024",
    "ege_change_2024",
    "budget_count_2024",
    "bvi_share_2024",
]
PROJECT_TITLE = "Прогноз бюджетного приёма"
SOURCE_2024 = "https://ege.hse.ru/rating/2024/98607722/all/"
SOURCE_2025 = "https://ege.hse.ru/rating/2025/102338950/all/"
METHOD = "https://ioe.hse.ru/pubs/share/direct/1156646626.pdf#page=9"
TEAL = "#0A6D65"


st.set_page_config(page_title=PROJECT_TITLE, layout="wide")
st.markdown(
    """
    <style>
    .block-container { max-width: 77rem; padding-top: 2rem; padding-bottom: 2rem; }
    header[data-testid="stHeader"] { height: 0; background: transparent; }
    [data-testid="stToolbar"] { display: none; }
    [data-testid="stTabs"] [role="tab"] { padding: .6rem 1rem; }
    .page-heading {
        background: #e8f4f0; border: 1px solid #d5e9e2; border-radius: 16px;
        padding: 1.15rem 1.4rem; margin-bottom: .35rem;
    }
    .page-heading h1 {
        color: #12363b; font-size: clamp(1.7rem, 3.2vw, 2.45rem); margin: 0;
        padding: 0 0 .35rem; letter-spacing: -.037em; line-height: 1.18;
    }
    .page-heading p { color: #3c6266; margin: 0; line-height: 1.45; }
    .result-card {
        background: #e8f4f0; border: 1px solid #d2e8de; border-radius: 13px;
        padding: .9rem 1.1rem; margin: .25rem 0 .45rem;
    }
    .result-label { color: #37646b; font-size: .88rem; font-weight: 600; }
    .result-value {
        color: #073f3b; font-size: 2.7rem; font-weight: 700;
        letter-spacing: -.045em; line-height: 1.2; margin: .11rem 0;
    }
    .result-unit { font-size: 1rem; letter-spacing: 0; font-weight: 600; }
    .result-change { color: #164b51; font-size: 1rem; margin-top: .22rem; }
    .field-grid {
        display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .55rem;
        margin: .25rem 0 .4rem;
    }
    .readout {
        background: #f0f4f7; border-radius: 8px; padding: .55rem .7rem;
        min-width: 0;
    }
    .readout span { display: block; color: #41616d; font-size: .81rem; }
    .readout strong { color: #152831; font-size: 1.1rem; }
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    <div class="page-heading">
        <h1>Прогноз бюджетного приёма</h1>
        <p>Средний балл ЕГЭ зачисленных в 2025 году по итогам кампании 2024 года</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "artifacts" / "model.joblib")


@st.cache_data
def load_inputs():
    metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    test = pd.read_csv(ROOT / "artifacts" / "test_predictions.csv")
    cases = pd.read_csv(ROOT / "data" / "usable.csv")
    return cases.sort_values("university_name").reset_index(drop=True), metrics, test


def number(value, decimals=2):
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",")


def signed(value):
    sign = "+" if value > 0 else "−" if value < 0 else ""
    return sign + number(abs(value))


def bound_score(value):
    return min(100.0, max(0.0, value))


def input_readout(values):
    rows = [
        ("Средний балл в 2024 году", number(values["ege_mean_2024"])),
        ("Изменение к 2023 году, балла", signed(values["ege_change_2024"])),
        ("Зачислено на бюджет в 2024 году", number(values["budget_count_2024"], 0)),
        ("Доля БВИ, %", number(100 * values["bvi_share_2024"])),
    ]
    blocks = [
        f'<div class="readout"><span>{label}</span><strong>{value}</strong></div>'
        for label, value in rows
    ]
    st.markdown(
        '<div class="field-grid">' + "".join(blocks) + "</div>",
        unsafe_allow_html=True,
    )


def manual_values(default):
    score, change = st.columns(2)
    with score:
        mean_score = st.number_input(
            "Средний балл в 2024 году", min_value=0.0, max_value=100.0,
            value=float(default["ege_mean_2024"]), step=0.1, format="%.2f",
        )
    with change:
        change_score = st.number_input(
            "Изменение к 2023 году, балла", min_value=-100.0, max_value=100.0,
            value=float(default["ege_change_2024"]), step=0.1, format="%.2f",
        )
    count, share = st.columns(2)
    with count:
        budget_count = st.number_input(
            "Зачислено на бюджет в 2024 году", min_value=1,
            value=int(default["budget_count_2024"]), step=1,
        )
    with share:
        bvi_percent = st.number_input(
            "Доля БВИ, %", min_value=0.0, max_value=100.0,
            value=round(100 * float(default["bvi_share_2024"]), 2),
            step=0.1, format="%.2f",
        )
    st.caption("Изменение равно баллу 2024 года минус балл 2023 года. БВИ означает зачисление без вступительных испытаний.")
    return dict(zip(FEATURES, [mean_score, change_score, budget_count, bvi_percent / 100]))


def show_forecast(cases, metrics, model):
    st.markdown("#### Прогноз среднего балла")
    st.caption("Ретроспективный пример для анализа приёмной кампании на уровне вуза или филиала.")
    input_column, result_column = st.columns([1.10, 1], gap="medium")
    names = cases["university_name"].tolist()
    default_index = next(
        (i for i, name in enumerate(names) if "станкин" in name.casefold() and "филиал" not in name.casefold()),
        0,
    )
    actual = None
    with input_column, st.container(border=True):
        st.markdown("**Показатели приёма за 2024 год**")
        mode = st.radio(
            "Способ задания показателей",
            ["Вуз из мониторинга", "Ручной сценарий"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if mode == "Вуз из мониторинга":
            name = st.selectbox("Вуз или филиал", names, index=default_index)
            selected = cases.loc[cases["university_name"].eq(name)].iloc[0]
            values = selected[FEATURES].to_dict()
            if pd.notna(selected["ege_mean_2025"]):
                actual = float(selected["ege_mean_2025"])
            input_readout(values)
        else:
            values = manual_values(cases.iloc[default_index])
            if any(
                not bounds[0] <= values[column] <= bounds[1]
                for column, bounds in metrics["feature_bounds"].items()
            ):
                st.warning("Часть значений выходит за диапазон обучения. Для такого сценария качество прогноза может быть ниже.")
        st.caption("В прогнозе используются сведения, доступные после кампании 2024 года.")

    feature_row = pd.DataFrame([values], columns=FEATURES)
    score_2024 = float(values["ege_mean_2024"])
    prediction = bound_score(score_2024 + float(model.predict(feature_row)[0]))
    delta = prediction - score_2024
    radius = float(metrics["uncertainty_radius"])
    nominal_coverage = number(100 * metrics["nominal_coverage"], 0)
    lower = bound_score(prediction - radius)
    upper = bound_score(prediction + radius)
    with result_column, st.container(border=True):
        st.markdown("**Оценка на 2025 год**")
        st.markdown(
            '<div class="result-card">'
            '<div class="result-label">Прогноз среднего балла ЕГЭ</div>'
            f'<div class="result-value">{number(prediction)} <span class="result-unit">балла</span></div>'
            f'<div class="result-change">{signed(delta)} балла к 2024 году</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**{nominal_coverage}%-ный ориентир** от **{number(lower)}** до **{number(upper)}** балла")
        st.caption("Ширина рассчитана по ошибкам на отдельной калибровочной выборке 2024 года. Для отдельного вуза возможна большая ошибка.")
        if actual is not None:
            st.markdown(f"**Опубликованный итог 2025 года** · {number(actual)} балла")
            st.caption("Фактический показатель показан отдельно для сравнения.")
        else:
            st.caption("Для ручного сценария опубликованного итога нет.")
    st.caption(
        "Прогноз отражает средний балл ЕГЭ уже зачисленных. Проходной балл конкретного конкурса определяется отдельно."
    )


def test_charts(test):
    dots = test.assign(university=test["university_name"])
    low = float(min(dots["ege_mean_2025"].min(), dots["prediction"].min())) - 2
    high = float(max(dots["ege_mean_2025"].max(), dots["prediction"].max())) + 2
    scale = alt.Scale(domain=[low, high], nice=False, zero=False)
    reference = alt.Chart(pd.DataFrame({"value": [low, high]})).mark_line(
        color="#9FB4BD", strokeDash=[4, 4]
    ).encode(x=alt.X("value:Q", scale=scale), y=alt.Y("value:Q", scale=scale))
    scatter = alt.Chart(dots).mark_circle(color=TEAL, opacity=0.70, size=48).encode(
        x=alt.X("ege_mean_2025:Q", title="Факт, баллы", scale=scale),
        y=alt.Y("prediction:Q", title="Прогноз, баллы", scale=scale),
        tooltip=[
            alt.Tooltip("university:N", title="Вуз"),
            alt.Tooltip("ege_mean_2025:Q", title="Факт", format=".2f"),
            alt.Tooltip("prediction:Q", title="Прогноз", format=".2f"),
        ],
    )
    error_chart = alt.Chart(dots).mark_bar(color=TEAL).encode(
        x=alt.X(
            "absolute_error:Q", title="Абсолютная ошибка, баллы",
            bin=alt.Bin(maxbins=14),
        ),
        y=alt.Y("count():Q", title="Число вузов"),
        tooltip=[alt.Tooltip("count():Q", title="Число вузов")],
    )
    with st.container():
        first, second = st.columns(2)
        with first:
            st.markdown("**Прогноз и опубликованный итог**")
            st.altair_chart((reference + scatter).properties(height=223), width="stretch")
        with second:
            st.markdown("**Распределение абсолютной ошибки**")
            st.altair_chart(error_chart.properties(height=223), width="stretch")


def show_quality(metrics, test):
    st.markdown("#### Качество на тестовой выборке")
    st.caption(
        f"Обучение · {metrics['n_train']} строк   •   "
        f"Калибровка 2024 · {metrics['n_calibration']}   •   Тест 2025 · {metrics['n_test']}"
    )
    quality = metrics["test"]
    mae_column, rmse_column, r2_column, coverage_column = st.columns(4)
    mae_column.metric("MAE, балла", number(quality["mae"]))
    rmse_column.metric("RMSE, балла", number(quality["rmse"]))
    r2_column.metric("R²", number(quality["r2"], 3))
    coverage_column.metric("Покрытие интервала", f"{number(100 * quality['interval_coverage'], 1)} %")
    st.caption(
        f"Базовый прогноз по баллу 2024 года дал MAE {number(quality['baseline_mae'])}, "
        f"RMSE {number(quality['baseline_rmse'])}, R² {number(quality['baseline_r2'], 3)}."
    )
    mae_gain = quality["baseline_mae"] - quality["mae"]
    st.caption(
        f"Отбор по MAE среди обучаемых моделей в 2024 году · {metrics['model_name']}. "
        f"На тесте 2025 года выигрыш по MAE составил {number(mae_gain)} балла."
    )
    test_charts(test)

    title_column, download_column = st.columns([1.5, 1])
    with title_column:
        st.markdown("**Вузы с наибольшими ошибками**")
    with download_column:
        st.download_button(
            "Скачать все тестовые прогнозы CSV",
            data=test.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
            file_name="test_predictions.csv",
            mime="text/csv",
        )
    errors = test.nlargest(10, "absolute_error")[
        ["university_name", "ege_mean_2025", "prediction", "absolute_error"]
    ].rename(columns={
        "university_name": "Вуз или филиал",
        "ege_mean_2025": "Факт",
        "prediction": "Прогноз",
        "absolute_error": "Ошибка, баллы",
    })
    st.dataframe(errors.round(2), hide_index=True, width="stretch", height=205)


try:
    demo_cases, model_metrics, test_cases = load_inputs()
    trained_model = load_model()
except FileNotFoundError:
    st.error("Отсутствуют данные или сохранённая модель. Проверьте комплект проекта по инструкции README.")
    st.stop()

forecast_tab, quality_tab = st.tabs(["Прогноз", "Качество модели"])
with forecast_tab:
    show_forecast(demo_cases, model_metrics, trained_model)
with quality_tab:
    show_quality(model_metrics, test_cases)

st.caption(
    "Источник данных · НИУ ВШЭ, мониторинг качества приёма. "
    f"[Таблица 2024]({SOURCE_2024}) · [Таблица 2025]({SOURCE_2025}) · [Методика]({METHOD})"
)
