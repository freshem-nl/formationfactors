"""DINOloket stratigraphic nomenclator: background information on the units of the lab samples.

Adapted from hydrogeology-explorer/explorer/dino_nomenclator.py, which reads the formations of the
Boven-Noordzee Groep. Here the members (laagpakketten) and beds (lagen) below them are read as well, because most
lab samples are labelled with a member (NAWO, DRGI, NIHO, ...). The records are cached as JSON; network access only
happens in refresh().

    python src/grouping_explorer/nomenclator.py          # (re)fetch, about 1-2 minutes

Source: TNO - Geologische Dienst Nederland, Stratigrafische Nomenclator van Nederland (DINOloket).
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/2-interim/grouping_explorer/dinoloket_nomenclator_NU.json"
BASE_URL = "https://www.dinoloket.nl"
GROUP_PATH = "/stratigrafische-nomenclator/boven-noordzee-groep"
# A plain Python user agent is blocked by the site; a browser-like one is not (as in hydrogeology-explorer).
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
REQUEST_DELAY_S = 0.2
FIELD_KEYS = {
    "Status": "status", "Lithologische beschrijving": "lithology", "Afzettingsmilieu": "environment",
    "Definitie ondergrens": "lower_boundary", "Definitie bovengrens": "upper_boundary",
    "Dikte indicatie": "thickness", "Geografische verbreiding": "extent",
    "Regionale correlatie": "regional_correlation", "Ouderdom": "age", "Oorsprong naam": "name_origin",
    "Vorige benaming(en)": "previous_names", "Gereviewed door (datum)": "reviewed",
}
SOURCE = ("TNO - Geologische Dienst Nederland, Stratigrafische Nomenclator van Nederland (DINOloket), "
          "Boven-Noordzee Groep: " + BASE_URL + GROUP_PATH)
LOGGER = logging.getLogger(__name__)


def _get(session, path):
    r = session.get(BASE_URL + path, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"  # the server does not declare it; the default guess garbles µm and diacritics
    return r.text


def _unit_links(html: str) -> list[tuple[str, str, str]]:
    """(code, name, path) of the nomenclator menu links on a page."""
    from bs4 import BeautifulSoup
    out = []
    for a in BeautifulSoup(html, "html.parser").select('a[href^="/stratigrafische-nomenclator/"]'):
        c = a.find("span", class_="code")
        if c is None:
            continue
        code = c.get_text(strip=True).rstrip(":").strip().upper()
        name = a.get_text(" ", strip=True)
        name = name[len(c.get_text(" ", strip=True)):].lstrip(":").strip() if name.startswith(
            c.get_text(" ", strip=True)) else name
        out.append((code, name, a["href"]))
    return out


def _parse(html: str, path: str) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    fields = {}
    for row in soup.select(".row.field"):
        label, value = row.select_one(".field-label"), row.select_one(".col-md-8")
        if label is None or value is None:
            continue
        lt, vt = label.get_text(strip=True), re.sub(r"\s+", " ", value.get_text(" ", strip=True))
        if lt and vt:
            fields[lt] = vt
    h1 = soup.find("h1")
    if h1 is None or "Code" not in fields:
        raise ValueError(f"unexpected page layout at {path}")
    rec = {"code": fields["Code"].strip().upper(), "name": h1.get_text(strip=True), "url": BASE_URL + path}
    for label, key in FIELD_KEYS.items():
        if label in fields:
            rec[key] = fields[label]
    return rec


def rank_of(name: str) -> str:
    n = name.lower()
    if "laagpakket" in n:
        return "laagpakket"
    if n.startswith("laag ") or " laag" in n:
        return "laag"
    if "formatie" in n:
        return "formatie"
    return "eenheid"


def refresh(path: Path = CACHE) -> dict:
    """Fetch every unit of the Boven-Noordzee Groep (formations, members, beds) and store them."""
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    todo = [(c, p) for c, _, p in _unit_links(_get(s, GROUP_PATH)) if re.fullmatch(r"NU[A-Z]{2,4}", c)]
    seen, records, errors = {c for c, _ in todo}, {}, []
    while todo:
        code, p = todo.pop(0)
        time.sleep(REQUEST_DELAY_S)
        try:
            html = _get(s, p)
            rec = _parse(html, p)
            rec["rank"] = rank_of(rec["name"])
            records[rec["code"]] = rec
            # members and beds of this unit: codes that extend this unit's code
            for c, _, sub in _unit_links(html):
                if c.startswith(code) and len(c) > len(code) and c not in seen and re.fullmatch(r"NU[A-Z]+", c):
                    seen.add(c)
                    todo.append((c, sub))
        except Exception as e:  # noqa: BLE001 - one failing page must not stop the rest
            LOGGER.exception("DINOloket fetch failed for %s", p)
            errors.append(f"{code} ({p}): {type(e).__name__}: {e}")
    for c, r in records.items():  # parent: the longest other code that is a prefix
        parents = [k for k in records if k != c and c.startswith(k)]
        r["parent"] = max(parents, key=len) if parents else None
    out = {"retrieved": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": SOURCE,
           "errors": errors, "units": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def load(path: Path = CACHE) -> dict | None:
    """The cached nomenclator, or None (no network access)."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def lookup(nom: dict, lab_code: str) -> dict | None:
    """Record for a lab stratigraphy code (without NU): exact NU+code, else the longest code that is a prefix
    (e.g. a bed missing from the nomenclator falls back to its member or formation)."""
    if not nom or not isinstance(lab_code, str):
        return None
    units = nom["units"]
    code = "NU" + lab_code.strip().upper()
    for n in range(len(code), 3, -1):
        r = units.get(code[:n])
        if r is not None:
            return {**r, "exact": n == len(code)}
    return None


def for_lab(nom: dict, codes) -> dict:
    """{lab code: record + parent chain names} for the stratigraphy codes of the lab table."""
    out = {}
    for c in sorted({c for c in codes if isinstance(c, str)}):
        r = lookup(nom, c)
        if r is None:
            continue
        chain, p = [], r.get("parent")
        while p and p in nom["units"]:
            chain.append({"code": p, "name": nom["units"][p]["name"]})
            p = nom["units"][p].get("parent")
        out[c] = {**r, "parents": chain}
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    res = refresh()
    ranks = {}
    for r in res["units"].values():
        ranks[r["rank"]] = ranks.get(r["rank"], 0) + 1
    print(f"{len(res['units'])} units {ranks}, {len(res['errors'])} errors -> {CACHE}")
    for e in res["errors"]:
        print("  ", e)
