from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

folder = Path(__file__).parent
st.set_page_config(page_title="Цена автомобиля", layout="centered")


@st.cache_resource
def load_model():
    with open(folder / "model.pickle", "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    cars = pd.read_csv(folder / "cars_eda.csv")
    cars["max_power"] = pd.to_numeric(cars["max_power"].str.split().str[0], errors="coerce")
    return cars


if not (folder / "model.pickle").exists():
    st.error("Сохраните модель в части 5 ноутбука.")
    st.stop()

model = load_model()
features = model[0].kw_args["columns"]
encoder = model[1][0]
ridge = model[1][-1]
categories = encoder.named_transformers_["onehot"].categories_

st.title("Цена подержанного автомобиля")
single, batch, eda, weights = st.tabs(["Одна машина", "CSV", "Данные", "Коэффициенты"])

with single:
    with st.form("car"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", 1983, 2020, 2014)
            km = st.number_input("Пробег, км", min_value=0, value=70000, step=1000)
            power = st.number_input("Мощность, bhp", min_value=0.1, value=82.0)
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1248)
            mileage = st.number_input("Экономичность, км/л или км/кг", min_value=0.0, value=19.37)
        with right:
            fuel = st.selectbox("Топливо", categories[0], index=1)
            seller = st.selectbox("Продавец", categories[1], index=1)
            transmission = st.selectbox("Коробка передач", categories[2], index=1)
            owner = st.selectbox("Владелец", categories[3])
            seats = st.selectbox("Количество мест", categories[4], index=2)
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    car = pd.DataFrame([dict(year=year, km_driven=km, fuel=fuel, seller_type=seller,
                             transmission=transmission, owner=owner, mileage=mileage,
                             engine=engine, max_power=power, seats=seats)])
    if submitted:
        price = model.predict(car)[0]
        if price > 0:
            st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))
        else:
            st.warning("Цена получилась нулевой или отрицательной. Проверьте данные.")

with batch:
    st.write("Одна строка — одна машина.")
    st.download_button("Скачать пример CSV", car.to_csv(index=False), "example.csv", "text/csv")
    uploaded = st.file_uploader("CSV (разделитель — запятая)", type="csv")
    if uploaded is not None:
        try:
            rows = pd.read_csv(uploaded)
            missing = [col for col in features if col not in rows]
            if missing:
                st.error("Не хватает столбцов " + ", ".join(missing))
            elif rows.empty:
                st.warning("В файле нет машин.")
            else:
                for col, options in zip(["fuel", "seller_type", "transmission", "owner", "seats"], categories):
                    if not rows[col].dropna().isin(options).all():
                        raise ValueError(f"Проверьте значения в столбце {col}")
                rows["predicted_price"] = model.predict(rows[features]).round(0)
                if (rows["predicted_price"] <= 0).any():
                    st.warning("Проверьте строки с ценой 0 или ниже.")
                st.dataframe(rows, hide_index=True)
                st.download_button("Скачать прогнозы", rows.to_csv(index=False), "predictions.csv", "text/csv")
        except (ValueError, TypeError, OverflowError) as error:
            st.error(f"Проверьте формат CSV. {error}")

with eda:
    cars = load_data()
    st.caption("В обучающей выборке 5 840 машин.")
    chart = st.selectbox("График", ["Распределение цен", "Цена и мощность", "Цена и коробка передач"])
    fig, ax = plt.subplots(figsize=(8, 4))
    if chart == "Распределение цен":
        sns.histplot(data=cars, x="selling_price", bins=60, ax=ax)
        ax.set(xlabel="Цена", ylabel="Количество машин")
        st.write("Медиана — 405 тыс., среднее — 523 тыс.")
    elif chart == "Цена и мощность":
        sns.scatterplot(data=cars, x="max_power", y="selling_price", alpha=0.3, s=14, ax=ax)
        ax.set(xlabel="Мощность, bhp", ylabel="Цена")
        st.write("Более мощные машины обычно стоят дороже.")
    else:
        sns.boxplot(data=cars, x="transmission", y="selling_price", showfliers=False, ax=ax)
        ax.set(xlabel="Коробка передач", ylabel="Цена")
        st.write("Медианная цена машины на автомате — 850 тыс., на механике — 386.5 тыс. Выбросы скрыты.")
    ax.ticklabel_format(style="plain", axis="x" if chart == "Распределение цен" else "y")
    st.pyplot(fig)
    plt.close(fig)

with weights:
    st.subheader("Коэффициенты Ridge")
    st.caption("Коэффициенты показывают, как меняется прогноз при росте признака на одно стандартное отклонение.")
    coef = pd.Series(ridge.coef_, index=encoder.get_feature_names_out()).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(coef.index, coef, color=["#bf6044" if x < 0 else "#16766c" for x in coef])
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Коэффициент")
    st.pyplot(fig)
    plt.close(fig)
