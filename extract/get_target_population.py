"""Filter MIMIC-III patients to create the target study cohort.

Filters by age >= 65, ICU LOS > 3 days, and alive at discharge.
Samples the resulting cohort and extracts all event data for sampled patients.
"""

import pandas as pd
from datetime import datetime
from tqdm import tqdm

import os
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=2000,
                        help="number of admissions in sample")
    parser.add_argument("--data_dir", type=str, default="data/MIMIC-III",
                        help="path to MIMIC-III data directory")
    args = parser.parse_args()
    return args


def get_age(dob: str, cur: str):
    format_str = r"%Y-%m-%d %H:%M:%S"
    dt_dob = datetime.strptime(dob, format_str)
    dt_cur = datetime.strptime(cur, format_str)
    difference = dt_cur - dt_dob
    age = int(difference.days / 365.25)
    return age


def filter_icu(target_path: str, sample_size: int) -> tuple[list[int], pd.DataFrame]:
    icu_df = pd.read_csv(f"{target_path}/ICUSTAYS.csv")
    admissions_df = pd.read_csv(f"{target_path}/ADMISSIONS.csv")
    patient_df = pd.read_csv(f"{target_path}/PATIENTS.csv")

    matched = icu_df.merge(patient_df[["SUBJECT_ID", "DOB"]], on="SUBJECT_ID", how="left")
    matched["age"] = matched.apply(lambda x: get_age(x["DOB"], x["INTIME"]), axis=1)

    filtered_icu = matched[matched["age"] >= 65]
    filtered_icu = filtered_icu[filtered_icu["LOS"] > 3]

    alive_adm = admissions_df[admissions_df["DEATHTIME"].isna()]
    alive_icu = filtered_icu[filtered_icu["HADM_ID"].isin(alive_adm["HADM_ID"])]
    sampled_icu = alive_icu.sample(n=sample_size)

    hadmids = sampled_icu["HADM_ID"].unique()
    return hadmids, sampled_icu


def main():
    args = parse_args()
    sample_size = args.sample_size
    data_dir = args.data_dir.rstrip("/")

    target_path = f"{data_dir}/target"

    hadmids, sampled_icu = filter_icu(data_dir, sample_size)

    os.makedirs(target_path, exist_ok=True)

    sampled_icu.to_csv(f"{target_path}/target_ICUSTAYS.csv", index=False)

    files = ["INPUTEVENTS_CV", "INPUTEVENTS_MV", "LABEVENTS",
             "CHARTEVENTS", "PRESCRIPTIONS", "NOTEEVENTS"]
    chunk_size = 10 ** 6

    for file in files:
        print(f"Processing {file}...")

        first_chunk = True
        for chunk in tqdm(
            pd.read_csv(f"{target_path}/{file}.csv", chunksize=chunk_size, low_memory=False)
        ):
            target_file = chunk[chunk["HADM_ID"].isin(hadmids)]
            if not target_file.empty:
                target_file.to_csv(
                    f"{target_path}/target_{file}.csv",
                    mode="a",
                    index=False,
                    header=first_chunk,
                )
                first_chunk = False

    print(f"Target population: {len(hadmids)} admissions sampled.")


if __name__ == "__main__":
    main()
