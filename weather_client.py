import requests
import pandas as pd
from typing import Tuple

class WeatherClient:
	def __init__(self):
		self.base_url = "https://archive-api.open-meteo.com/v1/archive"
		self.cache = {}

	def get_wind_data(self, lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
		cache_key = (round(lat, 3), round(lon, 3), start_date, end_date)
		if cache_key in self.cache:
			return self.cache[cache_key]
		params = {
			"latitude": lat,
			"longitude": lon,
			"start_date": start_date,
			"end_date": end_date,
			"hourly": "wind_speed_10m,wind_direction_10m",
			"timezone": "UTC",
		}
		resp = requests.get(self.base_url, params=params, timeout=30)
		resp.raise_for_status()
		data = resp.json()
		df = pd.DataFrame(data.get("hourly", {}))
		if "time" not in df:
			raise ValueError("Weather API response missing 'hourly.time'")
		df["time"] = pd.to_datetime(df["time"], utc=True)
		df = df.set_index("time").sort_index()
		self.cache[cache_key] = df
		return df

