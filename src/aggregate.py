"""Read UCMR 4 aggregate HAA records and harmonize sampling keys."""

import zipfile

import numpy as np
import pandas as pd

HAA_NAMES = {
    "MONOCHLOROACETIC ACID": "MCAA",
    "DICHLOROACETIC ACID": "DCAA",
    "TRICHLOROACETIC ACID": "TCAA",
    "MONOBROMOACETIC ACID": "MBAA",
    "DIBROMOACETIC ACID": "DBAA",
    "BROMOCHLOROACETIC ACID": "BCAA",
    "BROMODICHLOROACETIC ACID": "BDCAA",
    "CHLORODIBROMOACETIC ACID": "DBCAA",
    "TRIBROMOACETIC ACID": "TBAA",
    "HALOACETIC ACIDS - HAA5": "HAA5",
    "BROMIDE": "Br",
    "CARBON; TOTAL ORGANIC": "TOC",
}
ADDITIONAL = ["BCAA", "BDCAA", "DBCAA", "TBAA"]
REGULATED = ["MCAA", "DCAA", "TCAA", "MBAA", "DBAA"]
SPECIES = [*REGULATED, *ADDITIONAL]
EPA_SAMPLE = [
    "PWSID",
    "FacilityID",
    "SamplePointID",
    "CollectionDate",
    "SampleID",
    "SampleEventCode",
    "Region",
    "State",
    "Size",
    "FacilityWaterType",
    "MethodID",
]
EPA_VISIT = ["PWSID", "CollectionDate", "SampleEventCode"]


def occurrence(z, name, **kwargs):
    return pd.read_csv(
        z.open(name),
        sep="\t",
        encoding="cp1252",
        dtype=str,
        keep_default_na=False,
        **kwargs,
    )


def pivot_unique(table, index, column, values):
    deduplicated = table[[*index, column, *values]].drop_duplicates()
    compatible = ~deduplicated.duplicated([*index, column], keep=False)
    wide = deduplicated.loc[compatible].pivot(
        index=index, columns=column, values=values
    )
    wide.columns = [f"{label}_{bound}" for bound, label in wide.columns]
    return wide.reset_index()


def raw_visit_bounds(raw, visit, facility):
    cols = [*visit, "component", "lo", "hi"]
    exact = raw[[*cols, *facility]].drop_duplicates()
    # Retain the range of source measurements but require a single reported source
    # for the main raw-water input. Blending different intake waters needs flow data.
    wide = pivot_unique(exact, [*visit, *facility], "component", ["lo", "hi"])
    grouped = wide.groupby(visit, dropna=False)
    counts = grouped.size().rename("source_count")
    usable = grouped[["Br_lo", "Br_hi", "TOC_lo", "TOC_hi"]].first()
    usable.loc[counts.gt(1), :] = np.nan
    return usable.join(counts).reset_index()


def read_us(path):
    with zipfile.ZipFile(path) as z:
        parts = []
        for data in occurrence(z, "UCMR4_All.txt", chunksize=90000):
            match = (
                data.SamplePointType.eq("DS")
                & data.Contaminant.isin(["HAA5", "HAA6Br", "HAA9"])
                & data.Units.eq("µg/L")
                & data.AnalyticalResultsSign.eq("=")
            )
            parts.append(
                data.loc[match, [*EPA_SAMPLE, "Contaminant", "AnalyticalResultValue"]]
            )
        sample = pd.concat(parts, ignore_index=True)
        sample["reported"] = pd.to_numeric(
            sample.AnalyticalResultValue, errors="coerce"
        )
        complete = pivot_unique(
            sample.dropna(subset=["reported"]), EPA_SAMPLE, "Contaminant", ["reported"]
        )
        complete = complete.rename(
            columns={n + "_reported": n for n in ("HAA5", "HAA6Br", "HAA9")}
        )
        complete = complete.dropna(subset=["HAA5", "HAA9", "HAA6Br"]).copy()
        mass = complete["HAA9"] - complete["HAA5"]
        complete["is_coherent_sum"] = (
            mass.ge(-0.002)
            & (mass <= complete["HAA6Br"] + 0.002)
            & (complete["HAA6Br"] <= complete["HAA9"] + 0.002)
        )
        complete["HAA4_lo"] = mass.clip(lower=0)
        complete["HAA4_hi"] = np.nan
        indicators = occurrence(z, "UCMR4_HAA_Indicators.txt")
        raw = indicators.loc[
            indicators.SamplePointType.eq("SR")
            & indicators.Units.eq("µg/L")
            & indicators.AnalyticalResultsSign.isin(["<", "="])
        ].copy()
        raw["component"] = raw.Contaminant.map(
            {"bromide": "Br", "total organic carbon": "TOC"}
        )
        raw["hi"] = pd.to_numeric(raw.AnalyticalResultValue, errors="coerce")
        raw["lo"] = np.where(raw.AnalyticalResultsSign.eq("<"), 0, raw.hi)
        status = raw_visit_bounds(
            raw.dropna(subset=["hi", "component"]),
            EPA_VISIT,
            ["FacilityID", "SamplePointID"],
        )
        complete = complete.merge(
            status, on=EPA_VISIT, how="left", validate="many_to_one"
        )
        design = occurrence(z, "UCMR4_HAA_AddtlDataElem.txt")
        residual = design.loc[
            design.AdditionalDataElement.eq("DisinfectantResidual"),
            ["PWSID", "FacilityID", "SamplePointID", "SampleEventCode", "Response"],
        ]
        keys = residual.columns[:-1].tolist()
        residual = residual.drop_duplicates()
        residual = residual[~residual.duplicated(keys, keep=False)]
        complete = complete.merge(residual, on=keys, how="left", validate="many_to_one")
    dates = pd.to_datetime(complete.CollectionDate, format="%m/%d/%Y")
    complete["year"] = dates.dt.year
    complete["month"] = dates.dt.month
    complete["archive"] = "EPA_UCMR4"
    return complete.rename(
        columns={
            "PWSID": "system",
            "SampleID": "sample",
            "SamplePointID": "site",
            "Response": "disinfectant",
        }
    )
