"""Build per-patient timelines for the Discharge Summary (DS) task.

Extracts structured data (labs, charts, inputs, medications) and notes from
MIMIC-III target population, converts to narrative format, truncates to the
last 24h before discharge, and saves per-patient CSV + gold summary text.
"""

import pandas as pd
from datetime import datetime
from tqdm import tqdm
import os
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", type=str, default="both",
                        help="modality: both, notes, or tab")
    parser.add_argument("--window", type=int, default=24,
                        help="temporal context window: 24 or 48 hours")
    parser.add_argument("--data_dir", type=str, default="data/MIMIC-III",
                        help="path to MIMIC-III data directory")
    parser.add_argument("--output_dir", type=str, default="data/DS/input",
                        help="output directory for patient CSV files")
    parser.add_argument("--gold_dir", type=str, default="data/DS/gold",
                        help="output directory for ground-truth summaries")
    args = parser.parse_args()
    return args


def filter(labs: pd.DataFrame, charts: pd.DataFrame):
    duplicates = pd.merge(charts, labs, on=["CHARTTIME", "ITEM_DESC"], how="inner")
    duplicates_row_IDs = duplicates["ROW_ID_x"]
    charts = charts[~charts["ROW_ID"].isin(duplicates_row_IDs)]
    charts = charts[charts["WARNING"] != 0].reset_index(drop=True)
    labs = labs[labs["FLAG"] == "abnormal"]
    return labs, charts


def remove_duplicates_struc(df: pd.DataFrame) -> pd.DataFrame:
    meds = df[df["IS_MED"] == 1]
    new_df = df[df["IS_MED"] == 0]
    new_df["CHARTTIME"] = pd.to_datetime(new_df["CHARTTIME"], format="%Y-%m-%d %H:%M:%S")

    result = []
    for _, group in new_df.groupby(["VALUE", "VALUEUOM", "ITEM_DESC"]):
        group = group.sort_values(by="CHARTTIME")
        keep_indices = []
        last_time = None
        for index, row in group.iterrows():
            if last_time is None or (row["CHARTTIME"] - last_time).total_seconds() > 3600:
                keep_indices.append(index)
            last_time = row["CHARTTIME"]
        result.append(group.loc[keep_indices])

    if not result:
        return df

    target_df = pd.concat(result).sort_index()
    target_df["CHARTTIME"] = target_df["CHARTTIME"].dt.strftime("%Y-%m-%d %H:%M:%S")
    target_df = pd.concat((target_df, meds))
    target_df = target_df.sort_values(by="CHARTTIME")
    return target_df


def temporal_order_struc(tab_df: pd.DataFrame) -> pd.DataFrame:
    timestamps = tab_df["CHARTTIME"].unique()
    text = []
    for time in timestamps:
        output_str = ""
        time_df = tab_df[tab_df["CHARTTIME"] == time]
        for i in time_df.index:
            value = time_df.loc[i, "VALUE"] if not pd.isna(time_df.loc[i, "VALUE"]) else ""
            uom = time_df.loc[i, "VALUEUOM"] if not pd.isna(time_df.loc[i, "VALUEUOM"]) else ""
            desc = time_df.loc[i, "ITEM_DESC"]
            if "." in str(value):
                try:
                    value = f"{float(value):.2f}"
                except ValueError:
                    pass
            if time_df.loc[i, "IS_INPUT"] == 0 and value != "":
                output_str += f"{desc} is {value} {uom}. "
            elif time_df.loc[i, "IS_INPUT"] == 1:
                if value == "":
                    output_str += f"{desc} is administered. "
                else:
                    output_str += f"{value} {uom} of {desc} is administered. "
            elif time_df.loc[i, "IS_MED"] == 1:
                drug = time_df.loc[i, "DRUG"]
                value = time_df.loc[i, "PROD_STRENGTH"] if not pd.isna(time_df.loc[i, "PROD_STRENGTH"]) else ""
                if value == "":
                    output_str += f"{drug} is administered. "
                else:
                    output_str += f"{value} of {drug} is administered. "
        text.append(output_str)
    return pd.DataFrame(zip(timestamps, text), columns=["TIME", "TEXT"])


def get_structured(hadmid: int, tab_data, lookup) -> pd.DataFrame:
    lab_df, chart_df, input_df, meds_df = tab_data
    lab_items, chart_items = lookup

    patient_lab = lab_df[lab_df["HADM_ID"] == hadmid]
    patient_chart = chart_df[chart_df["HADM_ID"] == hadmid]
    patient_input = input_df[input_df["HADM_ID"] == hadmid]
    patient_meds = meds_df[meds_df["HADM_ID"] == hadmid]

    patient_lab["ITEM_DESC"] = patient_lab["ITEMID"].apply(
        lambda x: lab_items.loc[lab_items["ITEMID"] == x]["LABEL"].values[0])
    patient_chart["ITEM_DESC"] = patient_chart["ITEMID"].apply(
        lambda x: chart_items.loc[chart_items["ITEMID"] == x]["LABEL"].values[0])
    patient_input["ITEM_DESC"] = patient_input["ITEMID"].apply(
        lambda x: chart_items.loc[chart_items["ITEMID"] == x]["LABEL"].values[0])

    patient_input = patient_input.rename(columns={"AMOUNT": "VALUE", "AMOUNTUOM": "VALUEUOM"})
    patient_input["IS_INPUT"] = 1

    patient_meds["IS_MED"] = 1
    patient_meds = patient_meds.rename(columns={"STARTDATE": "CHARTTIME"})

    patient_lab, patient_chart = filter(patient_lab, patient_chart)

    patient_struc = pd.concat((patient_lab, patient_chart, patient_input, patient_meds))
    patient_struc["IS_INPUT"] = patient_struc["IS_INPUT"].apply(lambda x: 1 if x == 1 else 0)
    patient_struc["IS_MED"] = patient_struc["IS_MED"].apply(lambda x: 1 if x == 1 else 0)
    patient_struc = patient_struc.sort_values(by="CHARTTIME")
    patient_struc = patient_struc.reset_index(drop=True)

    patient_struc = remove_duplicates_struc(patient_struc)
    struc_tl = temporal_order_struc(patient_struc)
    return struc_tl


def temporal_order_note(note_df: pd.DataFrame) -> pd.DataFrame:
    timestamps = []
    text = []
    for i in note_df.index:
        ts = note_df.loc[i, "CHARTTIME"]
        cat = note_df.loc[i, "CATEGORY"]
        note_text = note_df.loc[i, "TEXT"]
        timestamps.append(ts)
        text.append(f"{cat} note: \n{note_text}")
    notes_tl = pd.DataFrame(zip(timestamps, text), columns=["TIME", "TEXT"])
    notes_tl = notes_tl.sort_values(by="TIME")
    return notes_tl


def get_notes(hadmid: int, notes: pd.DataFrame):
    patient_notes = notes[notes["HADM_ID"] == hadmid]
    patient_notes = patient_notes[patient_notes["CATEGORY"] != "Discharge summary"]
    notes_tl = temporal_order_note(patient_notes)
    notes_tl = notes_tl.drop_duplicates(subset=["TIME"], keep="last")

    discharge = patient_notes[patient_notes["CATEGORY"] == "Discharge summary"]
    if discharge.empty:
        print(f"{hadmid} has no discharge summary")
        return notes_tl, None
    else:
        discharge_txt = notes[notes["CATEGORY"] == "Discharge summary"]["TEXT"].values[0]
        return notes_tl, discharge_txt


def get_rel_times(df):
    format_str = r"%Y-%m-%d %H:%M:%S"
    rel_times = []
    for i in df.index:
        if i == 0:
            rel_times.append("First entry: ")
        else:
            previous_ts = str(df.iloc[i - 1]["TIME"])
            current_ts = str(df.iloc[i]["TIME"])
            if current_ts != "nan":
                previous_ts = datetime.strptime(previous_ts, format_str)
                current_ts = datetime.strptime(current_ts, format_str)
                difference = current_ts - previous_ts
                days = difference.days
                hours, remainder = divmod(difference.seconds, 3600)
                minutes = remainder // 60
                time_lst = []
                if days > 0:
                    time_lst.append(f"{days} day{'s' if days > 1 else ''}")
                if hours > 0:
                    time_lst.append(f"{hours} hour{'s' if hours > 1 else ''}")
                if minutes > 0:
                    time_lst.append(f"{minutes} minute{'s' if minutes > 1 else ''} later: ")
                rel_times.append(" ".join(time_lst))
            else:
                rel_times.append(None)
    df["REL_TIME"] = rel_times
    return df


def get_last_day(df: pd.DataFrame, window: int) -> pd.DataFrame:
    format_str = r"%Y-%m-%d %H:%M:%S"
    for i in df.index[::-1]:
        if i == len(df) - 1:
            last_entry = datetime.strptime(df.iloc[i]["TIME"], format_str)
        else:
            current_entry = datetime.strptime(df.iloc[i]["TIME"], format_str)
            diff_days = (last_entry - current_entry).days
            if window == 24:
                if diff_days != 0:
                    return df[i + 1:].reset_index(drop=True)
            elif window == 48:
                if diff_days >= 2:
                    return df[i + 1:].reset_index(drop=True)
    return df.reset_index(drop=True)


def format_result(df: pd.DataFrame) -> pd.DataFrame:
    col = df.pop("REL_TIME")
    df.insert(0, "REL_TIME", col)
    return df


def main():
    pd.options.mode.chained_assignment = None

    args = parse_args()
    modality = args.modality
    window = args.window
    data_dir = args.data_dir.rstrip("/")
    output_dir = args.output_dir.rstrip("/")
    gold_dir = args.gold_dir.rstrip("/")

    target_path = f"{data_dir}/target"

    icu_df = pd.read_csv(f"{target_path}/target_ICUSTAYS.csv")
    notes = pd.read_csv(f"{target_path}/target_NOTEEVENTS.csv")
    input_cv = pd.read_csv(f"{target_path}/target_INPUTEVENTS_CV.csv")
    input_mv = pd.read_csv(f"{target_path}/target_INPUTEVENTS_MV.csv")
    lab_df = pd.read_csv(f"{target_path}/target_LABEVENTS.csv")
    chart_df = pd.read_csv(f"{target_path}/target_CHARTEVENTS.csv")
    meds_df = pd.read_csv(f"{target_path}/target_PRESCRIPTIONS.csv")
    lab_items = pd.read_csv(f"{data_dir}/D_LABITEMS.csv")
    chart_items = pd.read_csv(f"{data_dir}/D_ITEMS.csv")

    admission_ids = icu_df["HADM_ID"].to_list()

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(gold_dir, exist_ok=True)

    for admission_id in tqdm(admission_ids):
        admission_id = int(admission_id)
        dbsource = icu_df[icu_df["HADM_ID"] == int(admission_id)]["DBSOURCE"].values[0]
        if dbsource == "carevue":
            input_df = input_cv
        else:
            input_df = input_mv

        tab_data = (lab_df, chart_df, input_df, meds_df)
        dictionaries = (lab_items, chart_items)

        structured_data = get_structured(admission_id, tab_data, dictionaries)
        note_data, gold_txt = get_notes(admission_id, notes)

        if modality == "both":
            combined_tl = pd.concat((structured_data, note_data))
        elif modality == "notes":
            combined_tl = note_data
        else:
            combined_tl = structured_data

        combined_tl = combined_tl.sort_values(by="TIME").reset_index(drop=True)
        combined_tl_rel = get_rel_times(combined_tl)
        combined_tl_rel = combined_tl_rel.dropna(subset=["TIME"])
        last_day = get_last_day(combined_tl_rel, window)
        formatted_last_day = format_result(last_day)

        if gold_txt is not None:
            with open(f"{gold_dir}/gtsummary_{admission_id}.txt", "w") as f:
                f.write(gold_txt)

        formatted_last_day.to_csv(
            f"{output_dir}/{window}_{modality}_{admission_id}.csv", index=False)

    print(f"DS extraction complete: {len(admission_ids)} patients → {output_dir}")


if __name__ == "__main__":
    main()
