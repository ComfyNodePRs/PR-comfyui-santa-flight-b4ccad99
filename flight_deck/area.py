"""Which part of a country a spot is in, for customs that differ within it. Rough borders in
degrees are enough here: they choose clothes, instruments and presents, not addresses."""
from __future__ import annotations


def code(country: str, lat: float, lon: float) -> str:
    """The area of a spot: "PE", or "PE:COAST" where a part of the country has customs of its own."""
    c = country
    def part(*tests) -> str:
        return next(("%s:%s" % (c, name) for name, hit in tests if hit), c)
    if c == "US":
        key = part(("HI", lon < -154 and lat < 24), ("AK", lat > 51), ("CA", lon < -114 and lat < 42), ("NW", lon < -114),
                   ("SW", lon < -102 and lat < 37.5), ("ROCKIES", lon < -102), ("LOUISIANA", -94 < lon < -88.5 and lat < 32), ("TEXAS", lon < -93.5 and lat < 36.5),
                   ("FLORIDA", lon > -87.5 and lat < 31), ("EAST", lon > -80.5 and lat > 36.5), ("SOUTH", lat < 37.5), ("MIDWEST", lon < -90), ("LAKES", True))
    elif c == "CA":
        key = part(("NORTH", lat > 58), ("WEST", lon < -114), ("MARITIME", lon > -67 and lat < 53 or lon > -60), ("QUEBEC", lon > -79 and lat > 45))
    elif c == "MX":
        key = part(("YUCATAN", lon > -92), ("NORTH", lat > 24), ("GULF", lon > -98 and lat < 20.5))
    elif c == "BR":
        key = part(("SOUTH", lat < -25), ("AMAZON", lon < -46 and lat > -12), ("NORTHEAST", lat > -18 and lon > -46))
    elif c == "AR":
        key = part(("SOUTH", lat < -38), ("NORTHWEST", lat > -33 and lon < -62))
    elif c == "CL":
        key = part(("EASTER", lon < -100), ("NORTH", lat > -30), ("SOUTH", lat < -38))
    elif c == "CO":
        key = part(("ANDES", lat < 7.5 and -77 < lon < -72))
    elif c == "PE":
        key = part(("COAST", lon < -76.3 and lat > -14.5 or lon < -78.5))
    elif c == "EC":
        key = part(("GALAPAGOS", lon < -79.5))
    elif c == "ES":
        key = part(("CANARY", lat < 30), ("SOUTH", lat < 38.6 and lon < -1), ("NORTH", lat > 42 and lon < -1), ("EAST", lon > -0.6))
    elif c == "PT":
        key = part(("ISLANDS", lon < -14))
    elif c == "FR":
        key = part(("CORSICA", lon > 8.4 and lat < 43.1), ("BRITTANY", lon < -1.5 and lat > 47), ("SOUTH", lat < 44.6))
    elif c == "IT":
        key = part(("SARDINIA", lon < 10 and lat < 41.4), ("SICILY", lat < 38.4 and lon < 15.65), ("SOUTH", lat < 41.6))
    elif c == "GB":
        key = part(("ULSTER", lon < -5.4 and 54 < lat < 55.4), ("SCOTLAND", lat > 55), ("WALES", lon < -3 and 51.35 < lat < 53.5), ("CORNWALL", lon < -4.2 and lat < 51.3))
    elif c == "GR":
        key = part(("CRETE", lat < 35.75 and lon < 26.5), ("ISLANDS", lon > 24.3 and lat < 40 or lon < 20.95 and lat < 39.9))
    elif c == "TR":
        key = part(("BLACKSEA", lat > 40.4 and lon > 31), ("WEST", lon < 31.5))
    elif c == "RU":
        key = part(("CAUCASUS", lat < 45.5 and 37 < lon < 49), ("STEPPE", 88 < lon < 118 and lat < 54), ("EAST", lon > 118), ("SIBERIA", lon > 60))
    elif c == "CN":
        key = part(("TIBET", 78 < lon < 100 and lat < 36), ("WEST", lon < 97), ("YUNNAN", lat < 28 and lon < 107), ("SOUTH", lat < 25.5 and lon < 117.5))
    elif c == "IN":
        key = part(("SOUTH", lat < 14.7 or lat < 17 and lon > 78), ("GOA", lat < 16 and lon < 75), ("NORTH", lat > 30), ("WEST", lon < 76.5 and lat > 20), ("EAST", lon > 86))
    elif c == "JP":
        key = part(("OKINAWA", lat < 28.5), ("NORTH", lat > 38.5))
    elif c == "ID":
        key = part(("SUMATRA", lon < 106 and lat > -6), ("BALI", 114.4 < lon < 116.8 and lat < -8), ("JAVA", lon < 114.5 and lat < -5), ("BORNEO", lon < 118.6 and lat > -5),
                   ("SULAWESI", lon < 125.5 and lat > -6.5), ("EAST", True))
    elif c == "PH":
        key = part(("SOUTH", lat < 9.5 and lon > 119.5 or lat < 8))
    elif c == "MY":
        key = part(("BORNEO", lon > 109))
    elif c == "AU":
        key = part(("NORTH", lat > -20))
    elif c == "ZA":
        key = part(("CAPE", lat < -31.5 and lon < 24))
    elif c == "TZ":
        key = part(("ZANZIBAR", lon > 39.1 and lat > -8.2))
    elif c == "EG":
        key = part(("NUBIA", lat < 25.5))
    elif c == "IR":
        key = part(("SOUTH", lat < 30.5))
    elif c in ("FI", "SE", "NO"):
        key = part(("NORTH", lat > 66))
    else:
        key = c
    return key
