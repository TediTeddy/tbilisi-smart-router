"""Great-circle (haversine) distances, written exactly like src/core/geo.js."""

import math

EARTH_DIAMETER_KM = 12742


def rad(deg: float) -> float:
    return deg * math.pi / 180


def km2(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Haversine distance in km between two (lat, lon) points."""
    d_lat = rad(b[0] - a[0])
    d_lon = rad(b[1] - a[1])
    x = math.sin(d_lat / 2) ** 2 + math.cos(rad(a[0])) * math.cos(rad(b[0])) * math.sin(d_lon / 2) ** 2
    return EARTH_DIAMETER_KM * math.asin(math.sqrt(x))
