// Geometry helpers. Every distance is great-circle (haversine) distance in kilometres.

export const EARTH_DIAMETER_KM = 12742;

export const rad = (deg) => (deg * Math.PI) / 180;

/** Haversine distance in km between two [lat, lon] points. */
export function km2(a, b) {
  const dLat = rad(b[0] - a[0]);
  const dLon = rad(b[1] - a[1]);
  const x = Math.sin(dLat / 2) ** 2 + Math.cos(rad(a[0])) * Math.cos(rad(b[0])) * Math.sin(dLon / 2) ** 2;
  return EARTH_DIAMETER_KM * Math.asin(Math.sqrt(x));
}
