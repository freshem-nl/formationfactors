"""Shared colours for lithoclasses and facies in the FF / ECs figures.

Lithoclasses follow the GeoTOP lithology legend (data/1-external/legends/lithology.leg). Unspecified sand (z)
has the same colour as zm there; it gets a lighter tint of it here so that the two can be told apart in a plot.
Facies: organisch as peat, fluviatiel light blue, marien sea green, glaciaal dark orange, eolisch tan.
"""


def _rgb(r, g, b):
    return f"#{r:02x}{g:02x}{b:02x}"


LITHO_COLOR = {
    "a": _rgb(192, 192, 192),    # antropogeen
    "v": _rgb(128, 64, 0),       # veen
    "k": _rgb(0, 128, 0),        # klei
    "kz": _rgb(191, 191, 0),     # kleiig zand, zandige klei en leem
    "zf": _rgb(255, 255, 0),     # fijn zand
    "zm": _rgb(253, 200, 15),    # matig fijn (midden) zand
    "zg": _rgb(213, 165, 2),     # grof zand
    "g": _rgb(168, 131, 2),      # grind
    "sch": _rgb(102, 102, 255),  # schelpen
    "z": _rgb(254, 228, 135),    # zand, d50 onbekend (GeoTOP: as zm; lighter here)
}

FACIES_COLOR = {
    "marien": "#2e8b57",      # sea green
    "fluviatiel": "#87cefa",  # light (sky) blue
    "glaciaal": "#ff8c00",    # dark orange
    "eolisch": "#d2b48c",     # tan
    "organisch": LITHO_COLOR["v"],
}

# text colour on a facies chip
FACIES_TEXT = {"marien": "white", "fluviatiel": "#0b0b0b", "glaciaal": "#0b0b0b", "eolisch": "#0b0b0b",
               "organisch": "white"}

MARKER_EDGE = "#4d4d4d"  # thin dark outline, so that light colours (zf yellow) stay visible on white
