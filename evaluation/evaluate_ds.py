import re
import os
import numpy as np
import torch
from rouge_score import rouge_scorer
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import sys
import argparse

sys.setrecursionlimit(10000)

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

# =========================
# QuickUMLS 已注释
# 原因：当前机器没有 QuickUMLS 数据库，例如 umls-simstring.db
# 如果以后安装好 QuickUMLS 数据库，再恢复下面相关代码
# =========================
# from quickumls import QuickUMLS
# quickumls = QuickUMLS(
#     "/home/qluai/lzy/longitudinal_clinical_summarization/QuickUMLS/",
#     threshold=0.9,
#     overlapping_criteria="score",
#     similarity_name="cosine",
# )

# tokenizer = AutoTokenizer.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
# model = AutoModel.from_pretrained("cambridgeltl/SapBERT-from-PubMedBERT-fulltext")

model_path = "/home/qluai/lzy/models/SapBERT-from-PubMedBERT-fulltext"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path)


def read_file(file_path):
    with open(file_path, "r") as file:
        return file.read()


def extract_sections(text, is_ground_truth=False):
    sections = {
        "Diagnosis": "",
        "Hospital Course": "",
        "Discharge Instructions": ""
    }

    if is_ground_truth:
        diagnosis_start = re.search(
            r"(Discharge Diagnosis:|DISCHARGED DIAGNOSES:|FINAL DIAGNOSIS:|DISCHARGE DIAGNOSIS:"
            r"|\[\*\*[^*]+\*\*\][ ]Diagnosis:)",
            text
        )
        hospital_course_start = re.search(
            r"(Brief Hospital Course:|HOSPITAL COURSE:"
            r"|\[\*\*[^*]+\*\*\][ ]Hospital Course:)",
            text
        )
        discharge_instructions_start = re.search(
            r"(Discharge Instructions:|DISCHARGE PLAN:|DISCHARGE INSTRUCTIONS/FOLLOWUP:"
            r"|RECOMMENDED FOLLOWUP:|FOLLOWUP: |Followup Instructions:"
            r"|\[\*\*[^*]+\*\*\][ ]Instructions:"
            r"|\[\*\*[^*]+\*\*\][ ]Discharge Instructions:)",
            text
        )

        diagnosis_end = re.search(
            r"Discharge Condition:|RECOMMENDED FOLLOWUP:|DISCHARGE INSTRUCTIONS/FOLLOWUP:"
            r"|DISCHARGE MEDICATIONS:|MEDICATIONS ON DISCHARGE:"
            r"|\[\*\*[^*]+\*\*\][ ]Condition:",
            text
        )
        hospital_course_end = re.search(
            r"(Discharge Medications:|DISCHARGE STATUS:|Medications on Admission:"
            r"|CONDITION ON DISCHARGE:|DISCHARGE DIAGNOSES:|DISCHARGE CONDITION:"
            r"|\[\*\*[^*]+\*\*\][ ]Medications:"
            r"|Discharge Disposition:|\[\*\*[^*]+\*\*\][ ]Disposition:)",
            text
        )
        discharge_instructions_end = re.search(
            r"Followup Instructions:|RECOMMENDED FOLLOW-UP"
            r"|\[\*\*[^*]+\*\*\][ ]Instructions:",
            text
        )

        if not discharge_instructions_end:
            discharge_instructions_end = re.search(
                r"\[\*\*First Name|\[\*\*Name",
                text
            )

        if diagnosis_start and diagnosis_end:
            sections["Diagnosis"] = text[
                diagnosis_start.end():diagnosis_end.start()
            ].strip()

        if hospital_course_start and hospital_course_end:
            sections["Hospital Course"] = text[
                hospital_course_start.end():hospital_course_end.start()
            ].strip()

        discharge_instructions_text = ""
        if discharge_instructions_start and discharge_instructions_end:
            discharge_instructions_text = text[
                discharge_instructions_start.end():discharge_instructions_end.start()
            ].strip()

        discharge_medications_start = re.search(
            r"(Discharge Medications:|MEDICATIONS AT THE TIME OF DISCHARGE:|MEDICATIONS ON DISCHARGE:|DISCHARGE MEDICATIONS:)",
            text
        )
        discharge_disposition_end = re.search(
            r"Discharge Disposition:|DISCHARGE STATUS:|FOLLOW-UP:|FOLLOW-UP PLANS:"
            r"|\[\*\*[^*]+\*\*\][ ]Disposition:",
            text
        )

        if not discharge_disposition_end:
            discharge_disposition_end = re.search(
                r"the patient's condition",
                text
            )

        if discharge_medications_start and discharge_disposition_end:
            discharge_instructions_text += "\n" + text[
                discharge_medications_start.end():discharge_disposition_end.start()
            ].strip()

        sections["Discharge Instructions"] = discharge_instructions_text

    else:
        diag_pattern = re.compile(r"Part 1: Diagnosis|## 1. Diagnosis:|# Diagnosis:")
        hosp_pattern = re.compile(r"Part 2: Hospital Course Summary|## 2. Hospital Course Summary:|# Brief Hospital Course:")
        discharge_pattern = re.compile(r"Part 3: Discharge Instructions|## 3. Discharge Instructions;|# Discharge Instructions:")

        diagnosis_match = diag_pattern.search(text)
        hospital_course_match = None
        discharge_instructions_match = None

        if diagnosis_match:
            hospital_course_match = hosp_pattern.search(
                text,
                pos=diagnosis_match.end()
            )
            if hospital_course_match:
                sections["Diagnosis"] = text[
                    diagnosis_match.end():hospital_course_match.start()
                ].strip()
            else:
                sections["Diagnosis"] = text[
                    diagnosis_match.end():
                ].strip()

        if hospital_course_match:
            discharge_instructions_match = discharge_pattern.search(
                text,
                pos=hospital_course_match.end()
            )
            if discharge_instructions_match:
                sections["Hospital Course"] = text[
                    hospital_course_match.end():discharge_instructions_match.start()
                ].strip()
            else:
                sections["Hospital Course"] = text[
                    hospital_course_match.end():
                ].strip()

        if discharge_instructions_match:
            next_diagnosis_match = diag_pattern.search(
                text,
                pos=discharge_instructions_match.end()
            )
            if next_diagnosis_match:
                sections["Discharge Instructions"] = text[
                    discharge_instructions_match.end():next_diagnosis_match.start()
                ].strip()
            else:
                sections["Discharge Instructions"] = text[
                    discharge_instructions_match.end():
                ].strip()

    return sections


# =========================
# QuickUMLS / CUI 相关代码已注释
# =========================
# SEMANTIC_TYPES = {
#     "Diagnosis": ["T047", "T061", "T023", "T170", "T201", "T048", "T074", "T121", "T031", "T060", "T056", "T034", "T029", "T046", "T191", "T190", "T184", "T033", "T037", "T041", "T109", "T190"],
#     "Hospital Course": ["T121", "T170", "T033", "T109", "T058", "T047", "T031", "T061", "T023", "T046", "T201", "T074", "T184", "T116", "T123", "T059", "T060", "T195", "T041", "T029"],
#     "Discharge Instructions": ["T121", "T033", "T170", "T184", "T109", "T047", "T061", "T023", "T058", "T074", "T031", "T201", "T046", "T041", "T195", "T040", "T116", "T037", "T039", "T123"],
# }
#
#
# def calculate_cui_fscore(generated_dir, ground_truth_dir):
#     section_scores = {section: [] for section in SEMANTIC_TYPES}
#
#     for gen_filename in os.listdir(generated_dir):
#         if not gen_filename.endswith(".txt"):
#             continue
#
#         match = re.match(r"48h_all_abs_(\d+)\.txt$", gen_filename)
#         if not match:
#             continue
#
#         base_id = match.group(1)
#         gt_filename = f"gtsummary_{base_id}.txt"
#
#         gen_text = read_file(os.path.join(generated_dir, gen_filename))
#         gt_text = read_file(os.path.join(ground_truth_dir, gt_filename))
#
#         gen_sections = extract_sections(gen_text, is_ground_truth=False)
#         gt_sections = extract_sections(gt_text, is_ground_truth=True)
#
#         for section, semantic_types in SEMANTIC_TYPES.items():
#             if section in gen_sections and section in gt_sections:
#                 gen_cuis = extract_cuis_with_filter(gen_sections[section], semantic_types)
#                 gt_cuis = extract_cuis_with_filter(gt_sections[section], semantic_types)
#                 _, _, f1 = calculate_cui_metrics(gen_cuis, gt_cuis)
#                 section_scores[section].append(f1)
#
#     results = {}
#     for section, scores in section_scores.items():
#         if scores:
#             results[section] = (np.mean(scores), np.std(scores))
#         else:
#             results[section] = (0.0, 0.0)
#     return results
#
#
# def extract_cuis_with_filter(text, semantic_types):
#     matches = quickumls.match(text, best_match=True, ignore_syntax=False)
#     cuis = set()
#     for match in matches:
#         for entry in match:
#             if any(semtype in entry["semtypes"] for semtype in semantic_types):
#                 cuis.add(entry["cui"])
#     return cuis
#
#
# def calculate_cui_metrics(pred_cuis, gold_cuis):
#     intersection = pred_cuis.intersection(gold_cuis)
#     precision = len(intersection) / len(pred_cuis) if pred_cuis else 0.0
#     recall = len(intersection) / len(gold_cuis) if gold_cuis else 0.0
#     f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
#     return precision, recall, f1


def collect_file_pairs(generated_dir, ground_truth_dir):
    file_pairs = []
    filename_pattern = re.compile(r"(?:gensummary|48h_all_abs)_(\d+)\.txt$")

    for gen_filename in os.listdir(generated_dir):
        if not gen_filename.endswith(".txt"):
            continue

        match = filename_pattern.match(gen_filename)
        if not match:
            continue

        base_id = match.group(1)
        gt_filename = f"gtsummary_{base_id}.txt"
        gt_path = os.path.join(ground_truth_dir, gt_filename)
        if not os.path.exists(gt_path):
            continue

        gen_path = os.path.join(generated_dir, gen_filename)
        file_pairs.append((gen_path, gt_path))

    return file_pairs


def calculate_rouge_l_for_all_files(file_pairs):
    section_scores = {
        "Diagnosis": [],
        "Hospital Course": [],
        "Discharge Instructions": []
    }
    per_file = {}
    full_text_scores = []

    for gen_path, gt_path in tqdm(file_pairs, desc="ROUGE-L"):
        gen_text = read_file(gen_path)
        gt_text = read_file(gt_path)
        base_id = os.path.basename(gen_path).replace("gensummary_", "").replace(".txt", "")

        gen_sections = extract_sections(gen_text, is_ground_truth=False)
        gt_sections = extract_sections(gt_text, is_ground_truth=True)

        file_scores = {}
        for section in section_scores:
            if gen_sections[section] and gt_sections[section]:
                score = scorer.score(
                    gt_sections[section],
                    gen_sections[section],
                )["rougeL"].fmeasure
                section_scores[section].append(score)
                file_scores[section] = score
        if file_scores:
            per_file[base_id] = file_scores

        # Full-text score: concatenate all 3 sections
        gen_full = "\n".join(
            gen_sections[s] for s in ["Diagnosis", "Hospital Course", "Discharge Instructions"]
        )
        gt_full = "\n".join(
            gt_sections[s] for s in ["Diagnosis", "Hospital Course", "Discharge Instructions"]
        )
        if gen_full.strip() and gt_full.strip():
            full_score = scorer.score(gt_full, gen_full)["rougeL"].fmeasure
            full_text_scores.append(full_score)

    results = {}
    for section, scores in section_scores.items():
        if scores:
            results[section] = (np.mean(scores), np.std(scores))
        else:
            results[section] = (0.0, 0.0)

    return results, per_file, full_text_scores


def greedy_cos_idf(
    ref_embedding,
    ref_mask,
    ref_idf,
    hyp_embedding,
    hyp_mask,
    hyp_idf,
    all_layers=False
):
    ref_embedding = ref_embedding / (
        ref_embedding.norm(dim=-1, keepdim=True) + 1e-8
    )
    hyp_embedding = hyp_embedding / (
        hyp_embedding.norm(dim=-1, keepdim=True) + 1e-8
    )

    sim = torch.bmm(hyp_embedding, ref_embedding.transpose(1, 2))

    masks = torch.bmm(
        hyp_mask.unsqueeze(2).float(),
        ref_mask.unsqueeze(1).float()
    )
    sim = sim * masks

    word_precision = sim.max(dim=2)[0]
    word_recall = sim.max(dim=1)[0]

    hyp_idf = hyp_idf / (hyp_idf.sum(dim=1, keepdim=True) + 1e-8)
    ref_idf = ref_idf / (ref_idf.sum(dim=1, keepdim=True) + 1e-8)

    P = (word_precision * hyp_idf).sum(dim=1)
    R = (word_recall * ref_idf).sum(dim=1)
    F = 2 * P * R / (P + R + 1e-8)

    return P, R, F


def evaluate_F1_greedy(ref_text, hyp_text, max_length=2048, use_idf=True):
    ref_encoding = tokenizer(
        ref_text,
        padding="longest",
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )
    hyp_encoding = tokenizer(
        hyp_text,
        padding="longest",
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    with torch.no_grad():
        ref_outputs = model(**ref_encoding)
        hyp_outputs = model(**hyp_encoding)

    ref_embeddings = ref_outputs.last_hidden_state
    hyp_embeddings = hyp_outputs.last_hidden_state

    ref_mask = ref_encoding.attention_mask
    hyp_mask = hyp_encoding.attention_mask

    ref_idf = torch.ones_like(ref_mask, dtype=torch.float)
    hyp_idf = torch.ones_like(hyp_mask, dtype=torch.float)

    _, _, F = greedy_cos_idf(
        ref_embeddings,
        ref_mask,
        ref_idf,
        hyp_embeddings,
        hyp_mask,
        hyp_idf,
        all_layers=False
    )

    return F.item()


def calculate_average_bert_score(file_pairs):
    section_scores = {
        "Diagnosis": [],
        "Hospital Course": [],
        "Discharge Instructions": []
    }
    per_file = {}
    full_text_scores = []

    for gen_path, gt_path in tqdm(file_pairs, desc="SapBERT"):
        gen_text = read_file(gen_path)
        gt_text = read_file(gt_path)
        base_id = os.path.basename(gen_path).replace("gensummary_", "").replace(".txt", "")

        gen_sections = extract_sections(gen_text, is_ground_truth=False)
        gt_sections = extract_sections(gt_text, is_ground_truth=True)

        file_scores = {}
        for section in section_scores:
            if gen_sections.get(section) and gt_sections.get(section):
                f1 = evaluate_F1_greedy(
                    gt_sections[section],
                    gen_sections[section]
                )
                section_scores[section].append(f1)
                file_scores[section] = f1
        if file_scores:
            per_file[base_id] = file_scores

        # Full-text score: concatenate all 3 sections
        gen_full = "\n".join(
            gen_sections[s] for s in ["Diagnosis", "Hospital Course", "Discharge Instructions"]
        )
        gt_full = "\n".join(
            gt_sections[s] for s in ["Diagnosis", "Hospital Course", "Discharge Instructions"]
        )
        if gen_full.strip() and gt_full.strip():
            full_f1 = evaluate_F1_greedy(gt_full, gen_full)
            full_text_scores.append(full_f1)

    results = {}
    for section, scores in section_scores.items():
        if scores:
            results[section] = (np.mean(scores), np.std(scores))
        else:
            results[section] = (0.0, 0.0)

    return results, per_file, full_text_scores


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate discharge summaries without QuickUMLS."
    )
    parser.add_argument(
        "--gen_dir",
        type=str,
        required=True,
        help="Path to generated summaries."
    )
    parser.add_argument(
        "--gt_dir",
        type=str,
        required=True,
        help="Path to ground truth summaries."
    )
    parser.add_argument(
        "--score-dir",
        type=str,
        default=None,
        help="Optional directory to save score JSON files."
    )

    args = parser.parse_args()

    if not os.path.isdir(args.gen_dir):
        raise SystemExit(f"Generated directory does not exist: {args.gen_dir}")
    if not os.path.isdir(args.gt_dir):
        raise SystemExit(f"Ground truth directory does not exist: {args.gt_dir}")

    file_pairs = collect_file_pairs(args.gen_dir, args.gt_dir)
    if not file_pairs:
        raise SystemExit(
            "No valid generated/ground-truth file pairs found. "
            "Expected generated filenames like gensummary_<id>.txt or 48h_all_abs_<id>.txt "
            f"in {args.gen_dir}, with matching gtsummary_<id>.txt files in {args.gt_dir}."
        )

    avg_rouge_scores, rouge_per_file, rouge_full_scores = calculate_rouge_l_for_all_files(file_pairs)
    avg_sapbert_scores, sapbert_per_file, sapbert_full_scores = calculate_average_bert_score(file_pairs)

    print("\nEvaluation Results:")
    print(f"Matched files: {len(file_pairs)}")

    print("\nROUGE-L F-scores:")
    for section, (mean_val, std_val) in avg_rouge_scores.items():
        print(f"{section}: {mean_val * 100:.2f} ± {std_val * 100:.2f}")

    print("\nSapBERT F-scores:")
    for section, (mean_val, std_val) in avg_sapbert_scores.items():
        print(f"{section}: {mean_val * 100:.2f} ± {std_val * 100:.2f}")

    # Build JSON-serializable scores
    rouge_json = {}
    for section, (mean_val, std_val) in avg_rouge_scores.items():
        rouge_json[section] = {"mean": float(mean_val), "std": float(std_val)}

    sapbert_json = {}
    for section, (mean_val, std_val) in avg_sapbert_scores.items():
        sapbert_json[section] = {"mean": float(mean_val), "std": float(std_val)}

    # Merge per-file scores: rouge_l + sapbert per patient
    per_file_json = {}
    for pid in set(list(rouge_per_file.keys()) + list(sapbert_per_file.keys())):
        per_file_json[pid] = {
            "rouge_l": rouge_per_file.get(pid, {}),
            "sapbert": sapbert_per_file.get(pid, {}),
        }

    # Compute total score from full concatenated text
    rouge_total_mean = float(np.mean(rouge_full_scores)) if rouge_full_scores else 0.0
    rouge_total_std = float(np.std(rouge_full_scores)) if rouge_full_scores else 0.0
    sapbert_total_mean = float(np.mean(sapbert_full_scores)) if sapbert_full_scores else 0.0
    sapbert_total_std = float(np.std(sapbert_full_scores)) if sapbert_full_scores else 0.0

    total_json = {
        "rouge_l": {"mean": rouge_total_mean, "std": rouge_total_std},
        "sapbert": {"mean": sapbert_total_mean, "std": sapbert_total_std},
    }

    print(f"\nTotal ROUGE-L (full text): {rouge_total_mean * 100:.2f} ± {rouge_total_std * 100:.2f}")
    print(f"Total SapBERT (full text): {sapbert_total_mean * 100:.2f} ± {sapbert_total_std * 100:.2f}")

    # Save scores if score-dir provided
    if args.score_dir:
        os.makedirs(args.score_dir, exist_ok=True)
        import json

        scores = {
            "rouge_l": rouge_json,
            "sapbert": sapbert_json,
            "per_file": per_file_json,
            "total": total_json,
        }
        for key, data in scores.items():
            path = os.path.join(args.score_dir, f"{key}.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"\nScores saved to: {args.score_dir}")


if __name__ == "__main__":
    main()
