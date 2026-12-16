"""Link the UCMR4 compound assays to the EPA group-release sample identifiers."""

import argparse
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate import ADDITIONAL, HAA_NAMES, REGULATED, SPECIES, pivot_unique, read_us

KEY = [
    "PWSID",
    "FacilityID",
    "SamplePointID",
    "SampleID",
    "CollectionDate",
    "SampleEventCode",
    "MethodID",
]
EXCEL_FIELDS = [
    *KEY,
    "Contaminant",
    "MRL",
    "AnalyticalResultsSign",
    "AnalyticalResultValue(µg/L)",
    "Region",
    "State",
    "SamplePointType",
    "MonitoringRequirement",
]
FIELD_NAMES = {"PWSID": "system", "SamplePointID": "site", "SampleID": "sample"}


def read_workbooks(path):
    with zipfile.ZipFile(path) as archive:
        names = sorted(
            n
            for n in archive.namelist()
            if "/data/UCMR4 FOIA/" in n and n.endswith(".xlsx")
        )
        if len(names) != 4:
            raise ValueError(f"Expected four FOIA workbooks, found {len(names)}")
        return pd.concat(
            [
                pd.read_excel(
                    BytesIO(archive.read(name)),
                    engine="calamine",
                    usecols=EXCEL_FIELDS,
                    dtype={n: str for n in KEY[:-3]},
                    keep_default_na=False,
                )
                for name in names
            ],
            ignore_index=True,
        )


def normalize_keys(frame):
    frame = frame.copy()
    frame["CollectionDate"] = pd.to_datetime(
        frame.CollectionDate, format="mixed"
    ).dt.strftime("%m/%d/%Y")
    for col in set(KEY).difference({"CollectionDate"}):
        frame[col] = frame[col].astype(str).str.strip()
    return frame


def compound_reports(raw):
    raw = normalize_keys(raw)
    raw["analyte"] = raw.Contaminant.str.upper().map(HAA_NAMES)
    raw = raw.loc[raw.analyte.isin(SPECIES) & raw.SamplePointType.eq("DS")].copy()
    raw["value"] = pd.to_numeric(raw["AnalyticalResultValue(µg/L)"], errors="coerce")
    raw["mrl"] = pd.to_numeric(raw.MRL, errors="coerce")
    cens = raw.AnalyticalResultsSign.eq("<")
    valid = (cens | (raw.AnalyticalResultsSign.eq("=") & raw.value.ge(0))) & raw.mrl.gt(
        0
    )
    good = raw.loc[valid].copy()
    good["lo"] = good.value.where(~cens.loc[valid], 0)
    good["hi"] = good.value.where(~cens.loc[valid], good.mrl)
    specs = good.groupby(
        ["analyte", "mrl", "AnalyticalResultsSign"], as_index=False
    ).agg(
        rows=("lo", "size"),
        minimum_reported=("lo", "min"),
        maximum_reported=("lo", "max"),
    )
    columns = [f"{a}_lo" for a in SPECIES]
    grouped = pivot_unique(good, KEY, "analyte", ["lo", "hi", "mrl"])
    clean = grouped.dropna(subset=columns).copy()
    tags = good[[*KEY, "State", "Region"]].drop_duplicates()
    tags = tags[~tags.duplicated(KEY, keep=False)]
    clean = clean.merge(tags, on=KEY, validate="one_to_one")
    clean["HAA4_lo"] = clean[[f"{a}_lo" for a in ADDITIONAL]].sum(axis=1).round(9)
    clean["HAA4_hi"] = clean[[f"{a}_hi" for a in ADDITIONAL]].sum(axis=1).round(9)
    clean["Br_pool"] = (clean.MBAA_lo + clean.DBAA_lo).round(9)
    clean["HAA5"] = clean[[f"{a}_lo" for a in REGULATED]].sum(axis=1).round(9)
    clean["HAA6Br"] = (clean.HAA4_lo + clean.Br_pool).round(9)
    clean["HAA9"] = (clean.HAA4_lo + clean.HAA5).round(9)
    clean["compound_count"] = len(SPECIES)
    return clean, specs, len(good)


def match_aggregates(compound, aggregate):
    aggregate = aggregate.loc[aggregate.archive.eq("EPA_UCMR4")].rename(
        columns={value: key for key, value in FIELD_NAMES.items()}
    )
    aggregate = normalize_keys(aggregate)
    compound = compound.assign(foia_event=compound.SampleEventCode)
    # The FOIA event uses SEH1–SEH4 for the same HAA events released
    # under SE1–SE4 in the group files.
    compound["SampleEventCode"] = compound.SampleEventCode.replace(
        {f"SEH{i}": f"SE{i}" for i in range(1, 5)}
    )
    optional = [
        "HAA5",
        "HAA6Br",
        "HAA9",
        "Br_lo",
        "Br_hi",
        "TOC_lo",
        "TOC_hi",
        "disinfectant",
        "Size",
        "FacilityWaterType",
    ]
    result = compound.merge(
        aggregate[[*KEY, *optional]],
        on=KEY,
        how="outer",
        validate="one_to_one",
        suffixes=("", "_group"),
        indicator=True,
    )
    exact = np.logical_and.reduce(
        [
            np.isclose(result[a], result[a + "_group"], atol=0.002, rtol=0)
            for a in ["HAA5", "HAA6Br", "HAA9"]
        ]
    )
    result["same_group_totals"] = exact
    result["report_source"] = result.pop("_merge").astype(str)
    parsed = pd.to_datetime(result.CollectionDate, format="%m/%d/%Y")
    result["year"], result["month"] = parsed.dt.year, parsed.dt.month
    return result.rename(columns=FIELD_NAMES)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("epa_zip", type=Path)
    p.add_argument("assay_zip", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    aggregate = read_us(args.epa_zip)
    compound, _, _ = compound_reports(read_workbooks(args.assay_zip))
    matched = match_aggregates(compound, aggregate)
    assert len(matched) == 63432 and matched.system.nunique() == 4924
    matched.to_parquet(args.output / "compound_matched.parquet", index=False)


if __name__ == "__main__":
    main()
