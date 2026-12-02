"""
This script creates the look-up table with values and distribution of the formation factor and surface conductivity for the monte carlo analysis to perform statistical analysis of the formation factor and surface conductivity, and to check for differences between facies.

output of this script:
1) look-up table with stratigraphy, lithoklasse, facies, and mean, std, and distribution of FF and ECs 

project: FRESHEM (11210255-005)
author: Romee van Dam (Deltares)
date: 19-08-26
"""

#%% 
# imports

import pandas as pd
from pathlib import Path
import os
import numpy as np
import re

#%% 
# paths and parameters

# run from basedir, assuming script resides in subdir of src/
os.chdir(os.path.join(os.path.dirname(__file__), "..", ".."))

path_input = Path("data/3-input")
path_geotop_codes = "data/1-external/GeoTOP_formaties_afzettingsmilieus _JanG_final.csv"
path_regis_codes = "data/1-external/regis_formaties_afzettingsmilieus _JanG_final.csv"
path_sample_data = f"{path_input}/20260304_tbl20_WPchloride_FFdata_with_facies.csv"

# run settings, overridable for a run on another lab table (defaults = the published v4 run):
#   FRESHEM_LAB_FILE  lab table (tbl20), FRESHEM_RUN_TAG  suffix of the output folder,
#   FRESHEM_SIP5      "1" include SIP5, "0" exclude
RUN_TAG = os.environ.get("FRESHEM_RUN_TAG", "")
OUT_ROOT = "data/4-output/ff_ecs_uncertainty" + (f"_{RUN_TAG}" if RUN_TAG else "")
SIP5 = os.environ.get("FRESHEM_SIP5", "0") == "1" # include (True) of exclude (False) SIP5
#   FRESHEM_LUT_VERSION  "v4" (default, the published tables) or "v5": v4 plus
#     - unit-specific statistics of the in-situ samples without a disturbed twin (deep units, n >= N_MIN_INSITU)
#     - derived distributions for Boom Clay (REGIS NMRUBO, k and kz), shells and gravel
#       (src/4-analyze/side_avenue_distributions.py, run that first)
#     - open water (unit WATER_CODE, as labelled by hem2chloride): F = 1, ECs = 0
LUT_VERSION = os.environ.get("FRESHEM_LUT_VERSION", "v4")
FN_LAB = Path(os.environ.get("FRESHEM_LAB_FILE", "data/3-input/lab_results/20260304_tbl20_WPchloride_FFdata.xlsx"))
FN_SIDE = Path(f"{OUT_ROOT}/side_avenues/side_avenue_distributions.json")
N_MIN_INSITU = 5
INSITU = os.environ.get("FRESHEM_LUT_INSITU", "1") == "1"  # "0": v5 without the in-situ unit statistics
INSITU_UNITS = None if INSITU else []  # None: every unit with enough in-situ samples
LUT_NAME = LUT_VERSION + ("" if INSITU or LUT_VERSION != "v5" else "_noinsitu")
WATER_CODE = 8000  # hem2chloride.WATER_CODE
#   FRESHEM_ECS_FLOOR  "value" or "missing": ECs at the reporting floor in the in-situ unit statistics (as in the
#                      statistics scripts, which make the other groups)
ECS_FLOOR = os.environ.get("FRESHEM_ECS_FLOOR", "value")

if SIP5 == True:
    print("SIP3 + SIP5 measurements")
    path_monte_carlo = Path(f"{OUT_ROOT}/SIP3_SIP5_combined/for_monte_carlo")
    path_results_strat_litho = f"{OUT_ROOT}/SIP3_SIP5_combined/dunn_test_results_lithostrat/median_mean_std_stratlitho_manual_groups.csv"
    str_sip = "_SIP3_SIP5"
else:
    print("only SIP3 measurements")
    path_monte_carlo =Path(f"{OUT_ROOT}/for_monte_carlo")
    path_results_strat_litho = f"{OUT_ROOT}/dunn_test_results_lithostrat/median_mean_std_stratlitho_manual_groups.csv"
    str_sip = "_SIP3"

path_results_facies_litho =  f"{path_monte_carlo}/lithofacies_for_monte_carlo.csv"
path_results_litho = f"{path_monte_carlo}/litho_for_monte_carlo.csv"
path_shells_gravel = f"data/4-output/unc_propagation_shellsgravel/FF_shells_gravel_for_monte_carlo.csv"

# mean_dist_ff_grind = 6.5 # Freshem-zeeland
# mean_dist_ff_schelpen = 5.0 # Freshem-zeeland

replacement_litho_a = "zm" # for "antropogeen" use statistics of this lithoklasse as replacement for missing values
replacement_litho_ecs_shells_gravel = "zg" # use ECs statistics of this lithoklasse as replacement for missing values in shells and gravel

conversion_factor = 1000/100 # from S/m to mS/cm

lithoklassen_naam = {"a": "antropogeen",
                     "v": "organisch materiaal (veen)",
                     "k": "klei",
                     "kz": "kleiig zand, zandige klei en leem",
                     "zf": "zand fijn",
                     "zm": "zand midden",
                     "zg": "zand grof",
                     "g": "grind",
                     "sch": "schelpen"}

lithoklassen_index = {"a": 0,
                     "v": 1,
                     "k": 2,
                     "kz": 3,
                     "zf": 5,
                     "zm": 6,
                     "zg": 7,
                     "g": 8,
                     "sch": 9}

path_monte_carlo.mkdir(exist_ok=True, parents=True)

#%%
# definitions


def simplify_strat_name(strat):
    """ Function to simplify stratigraphy code before lookup. Removes digits and small letters at the end of the code. """
    if pd.isna(strat):
        return np.nan

    strat = str(strat)

    # verwijder cijfers aan het eind
    strat = re.sub(r"\d+$", "", strat)

    # verwijder 2 kleine letters aan het eind (ga, gb, gc, gd, ge)
    strat = re.sub(r"[a-z]+$", "", strat)

    return strat

def make_strat_short_name(strat):
    """
    Convert voxel strat code to code used in statistics tables.

    Examples:
    NUNAWA1  -> NAWA
    NUECge   -> EC
    NUNAWOgd -> NAWOgd
    NUNIHO   -> NIHO
    CKMA     -> CKMA
    NMTO     -> NMTO
    """

    if pd.isna(strat):
        return np.nan

    strat = str(strat)

    # alleen NU-prefix verwijderen
    if strat.startswith("NU"):
        strat = strat[2:]

    return strat

#%%
# read in data

geotop_codes = pd.read_csv(path_geotop_codes)
regis_codes = pd.read_csv(path_regis_codes)
#df = pd.read_csv(path_sample_data, index_col=0)
results_litho = pd.read_csv(path_results_litho, index_col=0).reset_index()
results_strat_litho = pd.read_csv(path_results_strat_litho, index_col=0).reset_index()
results_facies_litho = pd.read_csv(path_results_facies_litho, index_col=0).reset_index()
results_shells_gravel = pd.read_csv(path_shells_gravel, index_col=0).reset_index()



#%%
# prepare stratigraphy codes

geotop_codes = geotop_codes.rename(
    columns={
        "STR_UNIT_CD": "unit_cd",
        "VOXEL_NR": "unit_nr",
    }
)

regis_codes = regis_codes.rename(
    columns={
        "formation": "unit_cd",
        "user_nr": "unit_nr",
    }
)


geotop_codes = geotop_codes[
    ["unit_cd", "unit_nr", "facies"]
]

regis_codes = regis_codes[
    ["unit_cd", "unit_nr", "facies"]
]

strat_codes = pd.concat(
    [geotop_codes, regis_codes],
    ignore_index=True
)


#%%
# prepare lithofacies groups
rows = []

for _, row in results_facies_litho.iterrows():

    litho = row["LITHOKLASSE_CD"]
    facies_group = row["facies_group"]

    for facies in facies_group.split("+"):

        rows.append({
            "LITHOKLASSE_CD": litho,
            "facies": facies,
            "facies_group": facies_group,
            "mean_log_ff": row["mean_log_ff"],
            "mean_log_surfcond": row["mean_log_surfcond"],
            "std_log_ff": row["std_log_ff"],
            "std_log_surfcond": row["std_log_surfcond"],
            "n": row["n"],
        })

facies_lookup = pd.DataFrame(rows)

#%%
df_litho_naam = pd.DataFrame({
    "LITHOKLASSE_CD": list(lithoklassen_naam.keys()),
    "lithoclass_id": [
        lithoklassen_index[k]
        for k in lithoklassen_naam.keys()
    ],
    "Lithoklasse_naam": list(lithoklassen_naam.values()),
})

lookup_table = (
    strat_codes.merge(df_litho_naam, how="cross")
)

lookup_table["strat_short_name"] = (
    lookup_table["unit_cd"]
    .apply(make_strat_short_name)
)

# raise warning if names are not unique after first simplification 
if len(lookup_table["strat_short_name"].unique()) != len(lookup_table["unit_cd"].unique()):
    raise ValueError(
        f"Aantal unieke strat_short_name ({len(lookup_table['strat_short_name'].unique())}) "
        f"is niet gelijk aan aantal unieke unit_cd codes ({len(lookup_table['unit_cd'].unique())})"
    )

lookup_table["strat_match"] = (
    lookup_table["strat_short_name"]
    .apply(simplify_strat_name)
)

lookup_table["mean_dist_ff"] = np.nan
lookup_table["mean_dist_surfcond"] = np.nan
lookup_table["std_dist_ff"] = np.nan
lookup_table["std_dist_surfcond"] = np.nan
lookup_table["dist_type"] = "NaN"
lookup_table["statistiek_literatuur"] = "NaN"
lookup_table["groepering_statistiek"] = "NaN"
lookup_table["n"] = np.nan

#%%
# create lookup table for monte carlo analysis

# =============================================================================
# 1: specifieke statistieken op stratigrafie-niveau
# =============================================================================

# stratigrafien die binnen de lithoklassen duidelijk significant van elkaar verschillen en vanuit geologisch oogpunt logisch zijn om te onderscheiden

# only SIP3
special_stats = [
    ("v", "NIHO", ["NIHO"]),
    ("v", "NIBA", ["NIBA"]),
    ("kz", "EC", ["EC"]),
    ("kz", "WA", ["WA"]),
    ("kz", "NAWA+NAWO", ["NAWA", "NAWO"]),
    ("kz", "BX+DRGI", ["BX", "DRGI"]) #DRGI niet voor DRUI denk ik 
]

#   FRESHEM_GROUPING="tests": unit groups that differ significantly from the rest of their facies group (Kruskal-Wallis
#   / Dunn and Mann-Whitney, alpha 0.1, FDR, n >= 5), on the disturbed + unpaired in-situ samples, ECs floor missing;
#   NIHO and NIBA kept by expert judgement
if os.environ.get("FRESHEM_GROUPING", "v4") == "tests":
    special_stats = [
        ("v", "NIHO", ["NIHO"]), ("v", "NIBA", ["NIBA"]),
        ("k", "NAWA", ["NAWA"]), ("k", "NAWO", ["NAWO"]),
        ("kz", "EC", ["EC"]), ("kz", "WA", ["WA"]), ("kz", "DRGI", ["DRGI"]), ("kz", "NAWO", ["NAWO"]),
        ("zf", "NAWO", ["NAWO"]),
        ("zm", "NASC", ["NASC"]), ("zm", "URVE", ["URVE"]), ("zm", "NAZA", ["NAZA"]),
        ("zg", "PZ", ["PZ"]), ("zg", "URVE", ["URVE"]),
    ]

for litho, strat_group, strats in special_stats:
    # haal waarden uit stratlitho resultaten tabel
    strat_stats = results_strat_litho.loc[
        (results_strat_litho["LITHOKLASSE_CD"] == litho)
        & (results_strat_litho["strat_group"] == strat_group)
    ].iloc[0]

    for strat in strats:

        allowed_facies = (
            lookup_table.loc[
                lookup_table["strat_match"] == strat,
                "facies"
            ]
            .dropna()
            .unique()
        )

        mask = (
            (lookup_table["LITHOKLASSE_CD"] == litho)
            & lookup_table["facies"].isin(allowed_facies)
            & lookup_table["strat_match"].apply(
                lambda x: x.startswith(strat)
            )
        )

        lookup_table.loc[mask, [
            "mean_dist_ff",
            "mean_dist_surfcond",
            "std_dist_ff",
            "std_dist_surfcond",
            "n"
        ]] = [
            strat_stats["mean_log_ff"],
            strat_stats["mean_log_surfcond"],
            strat_stats["std_log_ff"],
            strat_stats["std_log_surfcond"],
            strat_stats["n"]
        ]

        lookup_table.loc[mask, "dist_type"] = "lognorm"
        lookup_table.loc[mask, "statistiek_literatuur"] = "statistiek"
        lookup_table.loc[mask, "groepering_statistiek"] = (f"{litho}-[{strat_group}]")
        


#%% 

# =============================================================================
# 1b (v5). unit-specifieke statistiek van in-situ monsters zonder verstoorde tweeling, en Boomse klei
# =============================================================================

def insitu_unit_stats(fn_lab, sip5, n_min=N_MIN_INSITU):
    """ln-statistics of the in-situ samples (FF_inSitu, FF_inSitu_h) without a disturbed twin, per
    unit x lithoclass, and per unit for the pooled sand classes (zf, zm, zg), where n >= n_min.

    The twin of an in-situ sample (Fi###) is the disturbed sample Fd### of the same borehole. Units are the
    stratigraphy codes of the lab table without the -MG/-WG suffix. The pooled sand statistics apply to the
    sand classes of the unit without statistics of their own."""
    lab = pd.read_excel(fn_lab, keep_default_na=False, na_values=["", " ", "NULL", "NaN"])
    ff, ecs = "SIP3_FormationFactor_F_3W_unitless", "SIP3_SurfCond_Sigmas_3W_S/m"
    if sip5:
        m5 = lab[ecs].isna() & (lab["FF_SIP5"] == "Yes")
        lab.loc[m5, [ecs, ff]] = lab.loc[m5, ["SIP5_SurfCond_Sigmas_S/m", "SIP5_FormationFactor_F5_unitless"]].values
    lab["insitu"] = lab["Type_name"].str.contains("inSitu")
    lab["key"] = lab["Boornummer"] + "_" + lab["Sample_Nr"].str[2:]
    lab["litho"] = lab["LITHOKLASSE_CD"].fillna(lab["StratLithoklasse"].str[-2:])
    lab["unit"] = lab["Stratigrafie"].str.replace("-(MG|WG)", "", regex=True)
    twins = set(lab.loc[~lab.insitu, "key"])
    u = lab[lab.insitu & ~lab["key"].isin(twins) & lab[ff].notna() & lab[ecs].notna()]
    rows = []

    def stats(g, litho_group, lithos, unit):
        e = g[ecs].astype(float)
        if ECS_FLOOR == "missing":
            e = e[e > 1.01e-4]
        lf, le = np.log(g[ff].astype(float)), np.log(e)
        return {"unit": unit, "group": f"{litho_group}-[{unit} in situ]", "lithos": lithos, "n": len(g),
                "mean_log_ff": lf.mean(), "std_log_ff": lf.std(), "mean_log_surfcond": le.mean(),
                "std_log_surfcond": le.std(), "depth_median": g["SampleTop_m"].median()}

    for unit, gu in u.groupby("unit"):
        done = []
        for lit, g in gu.groupby("litho"):
            if len(g) >= n_min:
                rows.append(stats(g, lit, [lit], unit))
                done.append(lit)
        sand = gu[gu.litho.isin(["zf", "zm", "zg"])]
        rest = [l for l in ["zf", "zm", "zg"] if l not in done]
        if len(sand) >= n_min and rest:
            rows.append(stats(sand, "z", rest, unit))
    return pd.DataFrame(rows)


if LUT_VERSION == "v5":
    insitu_stats = insitu_unit_stats(FN_LAB, SIP5)
    if INSITU_UNITS is not None:
        insitu_stats = insitu_stats[insitu_stats.unit.isin(INSITU_UNITS)]
    print("in-situ unit statistics:")
    print(insitu_stats[["group", "lithos", "n", "mean_log_ff", "mean_log_surfcond", "depth_median"]])
    for _, r in insitu_stats.iterrows():
        mask = (lookup_table["LITHOKLASSE_CD"].isin(r["lithos"])
                & lookup_table["strat_match"].str.startswith(r["unit"]).fillna(False)
                & lookup_table["mean_dist_ff"].isna())
        lookup_table.loc[mask, ["mean_dist_ff", "mean_dist_surfcond", "std_dist_ff", "std_dist_surfcond", "n"]] = [
            r["mean_log_ff"], r["mean_log_surfcond"], r["std_log_ff"], r["std_log_surfcond"], r["n"]]
        lookup_table.loc[mask, "dist_type"] = "lognorm"
        lookup_table.loc[mask, "statistiek_literatuur"] = "statistiek"
        lookup_table.loc[mask, "groepering_statistiek"] = r["group"]
        print(f"  {r['group']}: {int(mask.sum())} look-up rows")

    import json
    if not FN_SIDE.exists():
        raise FileNotFoundError(f"{FN_SIDE}: run src/4-analyze/side_avenue_distributions.py first")
    side = json.loads(FN_SIDE.read_text())
    # Boom Clay: F from the HEM resistivity of the unit, ECs prior 0.01-0.05 S/m (a unit property: k and kz)
    b = side["boom"]
    mask = lookup_table["unit_cd"].str.startswith("NMRUBO") & lookup_table["LITHOKLASSE_CD"].isin(["k", "kz"])
    lookup_table.loc[mask, ["mean_dist_ff", "mean_dist_surfcond", "std_dist_ff", "std_dist_surfcond", "n"]] = [
        b["F_mu_ln"], b["ECs_mu_ln"], b["F_sigma_ln"], b["ECs_sigma_ln"], np.nan]
    lookup_table.loc[mask, "dist_type"] = "lognorm"
    lookup_table.loc[mask, "statistiek_literatuur"] = "afgeleid"
    lookup_table.loc[mask, "groepering_statistiek"] = "k-[RUBO HEM]"
    print(f"  Boom Clay: {int(mask.sum())} look-up rows")

# =============================================================================
# 2. Vul lookup-tabel met facies-binnen-litho statistieken
# =============================================================================

# vul vervolgens de lookup-tabel met de facies-binnen-litho statistieken, zodat voor de facies(groepen) die significant van elkaar verschillen de juiste statistiek wordt gebruikt.

lookup_table = lookup_table.merge(
    facies_lookup[
        [
            "LITHOKLASSE_CD",
            "facies",
            "facies_group",
            "n",
            "mean_log_ff",
            "mean_log_surfcond",
            "std_log_ff",
            "std_log_surfcond",
        ]
    ],
    left_on=["LITHOKLASSE_CD", "facies"],
    right_on=["LITHOKLASSE_CD", "facies"],
    how="left",
    suffixes=("", "_stat")
)

# vullen waar match gevonden is
mask = (lookup_table["mean_dist_ff"].isna() & lookup_table["mean_log_ff"].notna())

lookup_table.loc[mask, "mean_dist_ff"] = lookup_table.loc[mask, "mean_log_ff"].astype(float)
lookup_table.loc[mask, "mean_dist_surfcond"] = lookup_table.loc[mask, "mean_log_surfcond"].astype(float)
lookup_table.loc[mask, "std_dist_ff"] = lookup_table.loc[mask, "std_log_ff"].astype(float)
lookup_table.loc[mask, "std_dist_surfcond"] = lookup_table.loc[mask, "std_log_surfcond"].astype(float)
lookup_table.loc[mask, "n"] = lookup_table.loc[mask, "n_stat"].astype(float)
lookup_table.loc[mask, "dist_type"] = "lognorm"
lookup_table.loc[mask, "statistiek_literatuur"] = "statistiek"



lookup_table.loc[mask, "groepering_statistiek"] = (
    lookup_table.loc[mask, "LITHOKLASSE_CD"]
    + "-["
    + lookup_table.loc[mask, "facies_group"]
    + "]"
)

lookup_table = lookup_table.drop(
    columns=[
        "facies_group",
        "mean_log_ff",
        "mean_log_surfcond",
        "std_log_ff",
        "std_log_surfcond",
        "n_stat"
    ]
)



#%%
# =============================================================================
# 3. Vul lookup-tabel met litho statistieken
# =============================================================================

# Bij ontbrekende facies binnen lithoklassen wordt de statistiek van de lithoklasse gebruikt. Dit is vooral om te zorgen dat het monte carlo scrip niet vastloopt op zeldzame cominaties van lithoklasse en facies

df_litho = results_litho.copy()

lookup_table = lookup_table.merge(
    df_litho[
        [
            "LITHOKLASSE_CD",
            "n",
            "mean_log_ff",
            "mean_log_surfcond",
            "std_log_ff",
            "std_log_surfcond",
        ]
    ],
    left_on=["LITHOKLASSE_CD"],
    right_on=["LITHOKLASSE_CD"],
    how="left",
    suffixes=("", "_stat")
)

# vullen waar nog geen gegevens staan
mask = (lookup_table["mean_dist_ff"].isna() & lookup_table["mean_log_ff"].notna())

lookup_table.loc[mask, "mean_dist_ff"] = lookup_table.loc[mask, "mean_log_ff"].astype(float)
lookup_table.loc[mask, "mean_dist_surfcond"] = lookup_table.loc[mask, "mean_log_surfcond"].astype(float)
lookup_table.loc[mask, "std_dist_ff"] = lookup_table.loc[mask, "std_log_ff"].astype(float)
lookup_table.loc[mask, "std_dist_surfcond"] = lookup_table.loc[mask, "std_log_surfcond"].astype(float)
lookup_table.loc[mask, "n"] = lookup_table.loc[mask, "n_stat"].astype(float)
lookup_table.loc[mask, "dist_type"] = "lognorm"
lookup_table.loc[mask, "statistiek_literatuur"] = "statistiek"
lookup_table.loc[mask, "groepering_statistiek"] = (lookup_table.loc[mask, "LITHOKLASSE_CD"])

lookup_table = lookup_table.drop(
    columns=[
        "mean_log_ff",
        "mean_log_surfcond",
        "std_log_ff",
        "std_log_surfcond",
        "n_stat"
    ]
)

#%%

#%%
# =============================================================================
# 4. vul ontbrekende lithoklasse aan met literatuur waarde
# =============================================================================

lithoklasse_uit_literatuur = ["a", "g", "sch"]
if LUT_VERSION == "v5":  # gravel and shells: derived F = phi^-m, ECs of the generic zg statistics
    zg = lookup_table.loc[(lookup_table["LITHOKLASSE_CD"] == "zg") & (lookup_table["groepering_statistiek"] == "zg")]
    if zg.empty:
        raise ValueError("no row with the generic statistics of lithoclass 'zg'")
    zg = zg.iloc[0]
    for litho, key in [("g", "gravel"), ("sch", "shells")]:
        mask = (lookup_table["LITHOKLASSE_CD"] == litho) & lookup_table["mean_dist_ff"].isna()
        lookup_table.loc[mask, ["mean_dist_ff", "std_dist_ff", "mean_dist_surfcond", "std_dist_surfcond", "n"]] = [
            side[key]["F_mu_ln"], side[key]["F_sigma_ln"], zg["mean_dist_surfcond"], zg["std_dist_surfcond"], np.nan]
        lookup_table.loc[mask, "dist_type"] = "lognorm"
        lookup_table.loc[mask, "statistiek_literatuur"] = "afgeleid"
        lookup_table.loc[mask, "groepering_statistiek"] = f"{litho}-[phi^-m]"
    lithoklasse_uit_literatuur = ["a"]

mean_dist_ff_shells = results_shells_gravel.loc[results_shells_gravel["LITHOKLASSE_CD"] == "sch", "mean_log_ff"].values[0]
std_dist_ff_shells = results_shells_gravel.loc[results_shells_gravel["LITHOKLASSE_CD"] == "sch", "std_log_ff"].values[0]

mean_dist_ff_gravel = results_shells_gravel.loc[results_shells_gravel["LITHOKLASSE_CD"] == "g", "mean_log_ff"].values[0]
std_dist_ff_gravel = results_shells_gravel.loc[results_shells_gravel["LITHOKLASSE_CD"] == "g", "std_log_ff"].values[0]

replacement_ecs_shells_gravel = results_litho.loc[results_litho["LITHOKLASSE_CD"] == replacement_litho_ecs_shells_gravel]


for litho in lithoklasse_uit_literatuur:

    if litho == "g":
        mean_dist_ff = mean_dist_ff_gravel
        mean_dist_surfcond = replacement_ecs_shells_gravel["mean_log_surfcond"].values[0] #TODO: omzetten naar lognorm? hoe? of deze dan norm neerzetten?
        std_dist_ff = std_dist_ff_gravel
        std_dist_surfcond = replacement_ecs_shells_gravel["std_log_surfcond"].values[0]
        source = "ff_statistiek_porositeit_grind, ecs_statistiek_zg" # formation factor determined based on statistics porosity and ECs based on stats "zg"
        group = ""
        n = np.nan
        dist_type = "lognorm"
    elif litho == "sch":
        mean_dist_ff = mean_dist_ff_shells
        mean_dist_surfcond = replacement_ecs_shells_gravel["mean_log_surfcond"].values[0]
        std_dist_ff = std_dist_ff_shells
        std_dist_surfcond = replacement_ecs_shells_gravel["std_log_surfcond"].values[0]
        source = "ff_statistiek_porositeit_schelpen, ecs_statistiek_zg" # formation factor determined based on statistics porosity and ECs based on stats "zg"
        group = ""
        n = np.nan
        dist_type = "lognorm"
    elif litho == "a": # for "antropogeen" use the generic (lithoclass-level) statistics of replacement_litho_a, including its dist_type
        generic = lookup_table.loc[
            (lookup_table["LITHOKLASSE_CD"] == replacement_litho_a)
            & (lookup_table["groepering_statistiek"] == replacement_litho_a)
        ]
        if generic.empty:
            raise ValueError(
                f"no row with the generic statistics of lithoclass '{replacement_litho_a}' "
                f"(groepering_statistiek == '{replacement_litho_a}') to copy for 'a'"
            )
        generic = generic.iloc[0]
        mean_dist_ff = generic["mean_dist_ff"]
        mean_dist_surfcond = generic["mean_dist_surfcond"]
        std_dist_ff = generic["std_dist_ff"]
        std_dist_surfcond = generic["std_dist_surfcond"]
        n = generic["n"]
        source = generic["statistiek_literatuur"]
        group = generic["groepering_statistiek"]
        dist_type = generic["dist_type"]

    mask = ((lookup_table["LITHOKLASSE_CD"] == litho) & (lookup_table["mean_dist_ff"].isna()))

    lookup_table.loc[mask, [
        "mean_dist_ff",
        "mean_dist_surfcond",
        "std_dist_ff",
        "std_dist_surfcond",
        "n"
    ]] = [
        mean_dist_ff,
        mean_dist_surfcond,
        std_dist_ff,
        std_dist_surfcond,
        n
    ]

    lookup_table.loc[mask, "dist_type"] = dist_type
    lookup_table.loc[mask, "statistiek_literatuur"] = source
    lookup_table.loc[mask, "groepering_statistiek"] = group


#%%
# =============================================================================
# 5. visuele aanpassingen
# =============================================================================

# verander volgorde van kolommen zodat deze beter leesbaar is in excel
column_order = [
    "unit_cd",
    "unit_nr",
    "facies",
    "LITHOKLASSE_CD",
    "Lithoklasse_naam",
    "lithoclass_id",
    "strat_short_name",
    "strat_match",
    "mean_dist_ff",
    "std_dist_ff",
    "mean_dist_surfcond",
    "std_dist_surfcond",
    "dist_type",
    "statistiek_literatuur",
    "groepering_statistiek",
    "n",
]

lookup_table = lookup_table[column_order]

if LUT_VERSION == "v5":  # open water: F = 1 and ECs = 0, for every lithoclass (hem2chloride samples class 1)
    water = df_litho_naam.assign(unit_cd="WATER", unit_nr=WATER_CODE, facies="water", strat_short_name="WATER",
                                 strat_match="WATER", mean_dist_ff=1.0, std_dist_ff=0.0, mean_dist_surfcond=0.0,
                                 std_dist_surfcond=0.0, dist_type="norm", statistiek_literatuur="literatuur",
                                 groepering_statistiek="water", n=np.nan)
    lookup_table = pd.concat([lookup_table, water[column_order]], ignore_index=True)

lookup_table_geotop = lookup_table.loc[(lookup_table["unit_nr"] == 0) | (lookup_table["unit_nr"] >= 1000)]
lookup_table_regis = lookup_table.loc[(lookup_table["unit_nr"] > 0) & (lookup_table["unit_nr"] < 1000)]

#%%
# =============================================================================
# Add open water
# =============================================================================

open_water = df_litho_naam.copy()

open_water["unit_cd"] = "WATER"
open_water["unit_nr"] = 8000
open_water["facies"] = "overig"
open_water["strat_short_name"] = "WATER"
open_water["strat_match"] = "WATER"

open_water["mean_dist_ff"] = 1.0
open_water["std_dist_ff"] = 0.0
open_water["mean_dist_surfcond"] = 0.0
open_water["std_dist_surfcond"] = 0.0

open_water["dist_type"] = "norm"
open_water["statistiek_literatuur"] = "literatuur"
open_water["groepering_statistiek"] = "water"
open_water["n"] = np.nan

# zelfde kolomvolgorde als lookup table
open_water = open_water[column_order]

# toevoegen aan zowel GeoTOP als REGIS
lookup_table_geotop = pd.concat(
    [lookup_table_geotop, open_water],
    ignore_index=True
)

lookup_table_regis = pd.concat(
    [lookup_table_regis, open_water],
    ignore_index=True
)



#%%
# =============================================================================
# save
# =============================================================================

# lookup_table.to_csv(f"{path_monte_carlo}/look_up_table_ff_ECs.csv", index=False)
# lookup_table_geotop.to_csv(f"{path_monte_carlo}/look_up_table_ff_ECs_geotop.csv", index=False)
# lookup_table_regis.to_csv(f"{path_monte_carlo}/look_up_table_ff_ECs_regis.csv", index=False)

# add units
# multi index for units as second row in excel

units = {
    "unit_cd": "[-]",
    "unit_nr": "[-]",
    "facies": "[-]",
    "LITHOKLASSE_CD": "[-]",
    "lithoclass_id": "[-]",
    "Lithoklasse_naam": "[-]",
    "strat_short_name": "[-]",
    "strat_match": "[-]",
    "mean_dist_ff": "ln(FF[-]) or FF[-]", # de gemeten waarden van de FF en ECs zijn eerst getransformeerd naar ln, daarna is van deze set de mean, std etc berekend. Na het trekken van de waardes voor de monte carlo anlyse moet de getrokken waarde is terug getransformeed worden (i.e. np.exp((np.random.normal(mean_log_ff, std_log_ff))) 
    "std_dist_ff": "ln(FF[-]) or FF[-]",
    "mean_dist_surfcond": "ln(ECs[S/m]) or ECs[S/m]",  # zelfde verhaal als voor FF en daarna moet getrokken+teruggetransformeerde waarde nog omgerekend worden naar de juiste unit (van S/m naar naar mS/cm = terug getransformeerde waarde*1000/100)
    "std_dist_surfcond": "ln(ECs[S/m]) or ECs[S/m]",
    "dist_type": "[-]",
    "statistiek_literatuur": "[-]",
    "groepering_statistiek": "[-]",
    "n": "[-]",
}


lookup_excel = lookup_table.copy()
lookup_excel.columns = pd.MultiIndex.from_tuples(
    [(col, units.get(col, ""))
        for col in lookup_excel.columns])

lookup_excel_geotop = lookup_table_geotop.copy()
lookup_excel_geotop.columns = pd.MultiIndex.from_tuples(
    [(col, units.get(col, ""))
        for col in lookup_excel_geotop.columns])

lookup_excel_regis = lookup_table_regis.copy()
lookup_excel_regis.columns = pd.MultiIndex.from_tuples(
    [(col, units.get(col, ""))
        for col in lookup_excel_regis.columns])

# lookup_excel.to_excel(f"{path_monte_carlo}/look_up_table_ff_ECs.xlsx")
# lookup_excel_geotop.to_excel(f"{path_monte_carlo}/look_up_table_ff_ECs_geotop.xlsx")
# lookup_excel_regis.to_excel(f"{path_monte_carlo}/look_up_table_ff_ECs_regis.xlsx")

lookup_excel.to_csv(f"{path_monte_carlo}/look_up_table_ff_ECs_{LUT_NAME}_ln{str_sip}.csv", index=False)
lookup_excel_geotop.to_csv(f"{path_monte_carlo}/look_up_table_ff_ECs_geotop_{LUT_NAME}_ln{str_sip}.csv", index=False)
lookup_excel_regis.to_csv(f"{path_monte_carlo}/look_up_table_ff_ECs_regis_{LUT_NAME}_ln{str_sip}.csv", index=False)
if LUT_VERSION == "v5" and INSITU:
    insitu_stats.to_csv(f"{path_monte_carlo}/insitu_unit_statistics.csv", index=False)

#%%