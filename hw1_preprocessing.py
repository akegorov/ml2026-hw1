"""Подготовка новых автомобилей так же, как в заданиях 3–4"""
import pandas as pd


def prepare_cars(data, medians, columns):
    cars = data.loc[:, columns].copy()
    for col in ['mileage', 'engine', 'max_power']:
        numbers = cars[col].astype('string').str.split().str[0]
        cars[col] = pd.to_numeric(numbers, errors='coerce').astype(float)
    cars = cars.fillna(medians)
    cars[['engine', 'seats']] = cars[['engine', 'seats']].astype(int)
    return cars
