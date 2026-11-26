import os
import requests
import pandas as pd

# Get project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CITY_FILE = os.path.join(BASE_DIR, "data", "city_coordinates.csv")

city_df = pd.read_csv(CITY_FILE)


def weather_code_to_condition(code):
    """
    Convert Open-Meteo weather codes to our weather_iid labels.
    """

    if code == 0:
        return "Clear"

    elif code in [1, 2, 3]:
        return "Clouds"

    elif code in [45, 48]:
        return "Fog"

    elif code in [51, 53, 55, 56, 57]:
        return "Drizzle"

    elif code in [61, 63, 65, 66, 67]:
        return "Rain"

    elif code in [71, 73, 75, 77]:
        return "Snow"

    elif code in [80, 81, 82]:
        return "Rain"

    elif code in [85, 86]:
        return "Snow"

    elif code in [95, 96, 99]:
        return "Thunderstorm"

    else:
        return "Clear"


def get_weather_forecast(city, state):

    row = city_df[
        (city_df["city"] == city) &
        (city_df["state"] == state)
    ]

    if row.empty:
        raise ValueError(f"City '{city}' not found.")

    lat = row.iloc[0]["latitude"]
    lon = row.iloc[0]["longitude"]

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}"
        f"&longitude={lon}"
        "&daily=temperature_2m_max,"
        "temperature_2m_min,"
        "weathercode"
        "&forecast_days=14"
        "&timezone=auto"
    )

    response = requests.get(url)

    data = response.json()

    weather = pd.DataFrame({

        "date": data["daily"]["time"],

        "maxtempc": data["daily"]["temperature_2m_max"],

        "mintempc": data["daily"]["temperature_2m_min"],

        "weather_iid": [
            weather_code_to_condition(code)
            for code in data["daily"]["weathercode"]
        ]

    })

    return weather