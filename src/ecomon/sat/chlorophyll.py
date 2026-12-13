import io

import pandas as pd

ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chla1day.csv"
DATASET_END = "2022-07-24"


def erddap_query(year, box):
    south, north, west, east = box
    # с середины ноября по февраль солнце низко и спутник воду у камчатки не видит
    first, last = f"{year}-03-01", min(f"{year}-11-30", DATASET_END)
    # широта в этом наборе идет с севера на юг, поэтому сначала north
    return f"chlorophyll[({first}):1:({last})][({north}):1:({south})][({west}):1:({east})]"


def read_pixels(text):
    # вторая строка csv из erddap это единицы измерения
    df = pd.read_csv(io.StringIO(text), skiprows=[1])
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    return df.rename(columns={"latitude": "lat", "longitude": "lon"})


def daily_series(pixels):
    """медиана хлорофилла по точкам моря за день и доля точек моря без облаков."""
    valid = pixels.dropna(subset=["chlorophyll"])
    # суша в наборе всегда пустая, поэтому море это точки, где значение было хоть раз
    ocean = valid[["lat", "lon"]].drop_duplicates()
    daily = valid.groupby("time")["chlorophyll"].agg(["median", "count"])
    daily["share"] = daily["count"] / len(ocean)
    return daily.rename_axis("date").reset_index()
