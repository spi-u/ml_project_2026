import pandas as pd

from ecomon.connectors.base import ConnectorError


class PrecomputedSeries:
    # ряд посчитан заранее скриптом из scripts/ и лежит в data/sample/precomputed,
    # поэтому в сеть не ходим ни в каком режиме
    precomputed = True
    file_name = ""
    make_target = ""
    unit = ""

    def __init__(self, source_id, variables, client=None):
        self.source_id = source_id
        self.variables = variables

    def read(self, sample_dir):
        path = sample_dir / self.file_name
        if not path.exists():
            raise ConnectorError(f"нет файла {path}, запустите make {self.make_target}")
        return pd.read_csv(path)

    def parse(self, raw, site_id):
        df = raw[(raw["site_id"] == site_id) & raw["variable"].isin(self.variables)]
        return pd.DataFrame(
            {
                "ts": pd.to_datetime(df["date"]).dt.tz_localize("UTC"),
                "site_id": site_id,
                "source": self.source_id,
                "variable": df["variable"],
                "value": df["value"].astype("float64"),
                "unit": self.unit,
                "confidence": df["confidence"].astype("float64"),
                "is_synthetic": df["is_synthetic"].astype(bool),
            }
        ).reset_index(drop=True)


class BirdnetRecorder(PrecomputedSeries):
    file_name = "precomputed/recorder.csv"
    make_target = "recorder"
    unit = "клипов"


class ModisChlorophyll(PrecomputedSeries):
    # медиана хлорофилла по морю у берега за день, confidence это доля моря без облаков
    file_name = "precomputed/chlorophyll.csv"
    make_target = "chlorophyll"
    unit = "мг/м3"


class LandsatThermal(PrecomputedSeries):
    # площадь пикселей, где тепло отклонилось от нормы в двух снимках подряд,
    # confidence это доля окна без облаков
    file_name = "precomputed/thermal.csv"
    make_target = "thermal"
    unit = "га"
