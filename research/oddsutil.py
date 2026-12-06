"""Shared helpers for the market research scripts (no side effects on import)."""
import numpy as np


def ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def dec(a):
    a = float(a)
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


NAME = {"ANA": "anaheimducks", "BOS": "bostonbruins", "BUF": "buffalosabres", "CAR": "carolinahurricanes",
        "CBJ": "columbusbluejackets", "CGY": "calgaryflames", "CHI": "chicagoblackhawks", "COL": "coloradoavalanche",
        "DAL": "dallasstars", "DET": "detroitredwings", "EDM": "edmontonoilers", "FLA": "floridapanthers",
        "LAK": "losangeleskings", "MIN": "minnesotawild", "MTL": "montrealcanadiens", "NJD": "newjerseydevils",
        "NSH": "nashvillepredators", "NYI": "newyorkislanders", "NYR": "newyorkrangers", "OTT": "ottawasenators",
        "PHI": "philadelphiaflyers", "PIT": "pittsburghpenguins", "SEA": "seattlekraken", "SJS": "sanjosesharks",
        "STL": "stlouisblues", "TBL": "tampabaylightning", "TOR": "torontomapleleafs", "UTA": "utahmammoth",
        "VAN": "vancouvercanucks", "VGK": "vegasgoldenknights", "WPG": "winnipegjets", "WSH": "washingtoncapitals"}
alt = {"utahhockeyclub": "UTA", "utahmammoth": "UTA"}
