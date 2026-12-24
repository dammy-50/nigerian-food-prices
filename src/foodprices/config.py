"""Everything the design fixed in advance, in one place."""

URL = "https://fdw.fews.net/api/marketpricefacts/"
FIRST_YEAR = 2008

STATES = ("Adamawa", "Borno", "Kano", "Katsina", "Oyo", "Yobe", "Zamfara")
LIVESTOCK = ("Cattle (Male)", "Goats (Male)", "Sheep (Male)")
FUELS = ("Gasoline", "Diesel")
HORIZONS = (1, 3, 6)

# One price series is one unique combination of these.
SERIES = ["admin_1", "market", "product", "price_type", "unit", "product_source"]
COLUMNS = [*SERIES, "period_date", "value"]

STALE_DAYS = 75

# Months when FEWS NET itself has no prices for these states, or hardly any.
KNOWN_GAPS = ("2014-05", "2014-06", "2025-02", "2025-03")
