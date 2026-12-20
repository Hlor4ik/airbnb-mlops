from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(file, label):
    try:
        frame = pd.read_csv(file)
    except (ValueError, OSError):
        st.error(f"{label}. Не удалось прочитать CSV. Проверьте разделитель и кодировку.")
        st.stop()
    if "prediction" not in frame:
        st.error(f"{label}. В CSV нужен столбец prediction.")
        st.stop()

    values = pd.to_numeric(frame["prediction"], errors="coerce")
    if values.empty or not np.isfinite(values).all():
        st.error(f"{label}. В столбце prediction должны быть числа без пропусков.")
        st.stop()
    return values


st.set_page_config(page_title="Прогноз цены Airbnb", layout="wide")
st.title("Прогноз цены жилья Airbnb")
st.write("Загрузите один или два CSV со столбцом `prediction`. Каждая строка — прогноз для одного объявления.")

left, right = st.columns(2)
base = left.file_uploader("Базовая выборка", type="csv")
new = right.file_uploader("Новая выборка", type="csv")

if base is None and new is None:
    examples = Path(__file__).parent / "examples"
    files = {"Март": examples / "march.csv", "Сентябрь": examples / "september.csv"}
    st.caption("Пример из тестовой выборки за 2026 год. По 100 прогнозов на каждый месяц.")
else:
    files = {"Базовая": base, "Новая": new}

samples = {name: read_predictions(file, name) for name, file in files.items() if file is not None}
previous = None
for label, values in samples.items():
    st.subheader(label)
    columns = st.columns(4)
    columns[0].metric("Объявления", len(values))
    stats = {"Средняя цена": values.mean(), "Медиана": values.median(), "90-й процентиль": values.quantile(0.9)}
    for column, (name, value) in zip(columns[1:], stats.items()):
        diff = None if previous is None else f"{value - previous[name]:+.2f}"
        column.metric(name, f"{value:.2f}", delta=diff, delta_color="off")
    previous = stats

if len(samples) == 2:
    st.caption("Разница под ценой показывает, на сколько вторая выборка выше или ниже первой.")

st.subheader("Распределение прогнозов")
st.caption("Интервалы цен одинаковые для всех выборок. Доли позволяют сравнивать разные по размеру файлы.")
bins = np.histogram_bin_edges(pd.concat(samples.values()), bins=20)
histogram = {"Цена": (bins[1:] + bins[:-1]) / 2}
for name, values in samples.items():
    counts, _ = np.histogram(values, bins=bins)
    histogram[name] = counts / len(values) * 100
st.bar_chart(pd.DataFrame(histogram), x="Цена", y=list(samples), stack=False,
             x_label="Середина интервала цены", y_label="Доля объявлений, %")

st.subheader("Цены по процентилям")
st.caption("Например, на отметке 50 показана медианная цена, а на отметке 90 — цена, которую не превышают 90% прогнозов.")
percentiles = np.arange(101)
curves = {"Процентиль": percentiles}
for name, values in samples.items():
    curves[name] = np.percentile(values, percentiles)
st.line_chart(pd.DataFrame(curves), x="Процентиль", y=list(samples), y_label="Цена")
