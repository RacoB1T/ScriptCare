import re
import os
import sys
import pandas as pd
import numpy as np
from rouge_score import rouge_scorer
import torch
from transformers import AutoTokenizer, AutoModel
# from quickumls import QuickUMLS
import sys
import argparse


sys.setrecursionlimit(10000)

scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

# =========================
# QuickUMLS 已注释
# 原因：当前机器没有 QuickUMLS 数据库，例如 umls-simstring.db
# 如果以后安装好 QuickUMLS 数据库，再恢复下面相关代码
# =========================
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
model.eval()

# =========================
# QuickUMLS / CUI 相关代码已注释
# =========================
# SEMANTIC_TYPES = {"T170", "T033", "T074", "T047", "T201", "T046", "T184",
#     "T031", "T029", "T023", "T041", "T048", "T061"}

def read_generated_text(file_path):
    df = pd.read_csv(file_path)
    return " ".join(df['TEXT'].astype(str).tolist())

def read_ground_truth_text(file_path, days=None):
    df = pd.read_csv(file_path)
    if days is not None:
        df = df[df['DAY'].isin(days)]
    return " ".join(df['TEXT'].astype(str).tolist())

def is_empty_text(text):
    return not text or not text.strip()

def collect_file_pairs(generated_dir, ground_truth_dir):
    file_pairs = []

    for gen_filename in sorted(os.listdir(generated_dir)):
        if not gen_filename.startswith("genpns"):
            continue

        file_id = gen_filename.split("_")[1].replace(".csv", "")
        gt_filename = f"gt_{file_id}.csv"

        gen_file_path = os.path.join(generated_dir, gen_filename)
        gt_file_path = os.path.join(ground_truth_dir, gt_filename)

        if not os.path.exists(gt_file_path):
            print(f"  [WARN] Missing ground truth file: {gt_filename}", flush=True)
            continue

        file_pairs.append((gen_file_path, gt_file_path))

    return file_pairs

def calculate_rouge_l_f1(file_pairs):
    f1_scores = []
    per_file = {}
    total_files = len(file_pairs)

    for idx, (gen_file_path, gt_file_path) in enumerate(file_pairs, start=1):
        gen_df = pd.read_csv(gen_file_path)
        gen_days = set(gen_df['DAY'].tolist())
        gen_text = " ".join(gen_df['TEXT'].astype(str).tolist())
        gt_text = read_ground_truth_text(gt_file_path, days=gen_days)
        file_id = os.path.basename(gen_file_path).split("_")[1].replace(".csv", "")

        print(
            f"    ROUGE-L [{idx}/{total_files}] {os.path.basename(gen_file_path)} "
            f"(gen_chars={len(gen_text)}, gt_chars={len(gt_text)}, days={len(gen_days)})",
            flush=True,
        )
        if is_empty_text(gen_text) or is_empty_text(gt_text):
            print(
                f"    [WARN] Empty text, assign ROUGE-L=0: "
                f"{os.path.basename(gen_file_path)}",
                flush=True,
            )
            f1_scores.append(0.0)
            per_file[file_id] = 0.0
            continue

        f1_score = scorer.score(gt_text, gen_text)['rougeL'].fmeasure
        f1_scores.append(f1_score)
        per_file[file_id] = float(f1_score)

    if f1_scores:
        return (np.mean(f1_scores), np.std(f1_scores)), per_file
    else:
        return (0.0, 0.0), {}

def greedy_cos_idf(ref_embedding, ref_mask, ref_idf,
                   hyp_embedding, hyp_mask, hyp_idf,
                   all_layers=False):

    ref_embedding = ref_embedding / (ref_embedding.norm(dim=-1, keepdim=True) + 1e-8)
    hyp_embedding = hyp_embedding / (hyp_embedding.norm(dim=-1, keepdim=True) + 1e-8)
    
    sim = torch.bmm(hyp_embedding, ref_embedding.transpose(1, 2))
    
    masks = torch.bmm(hyp_mask.unsqueeze(2).float(), ref_mask.unsqueeze(1).float())
    sim = sim * masks  

    word_precision = sim.max(dim=2)[0] 
    word_recall = sim.max(dim=1)[0]     

    hyp_idf = hyp_idf / (hyp_idf.sum(dim=1, keepdim=True) + 1e-8)
    ref_idf = ref_idf / (ref_idf.sum(dim=1, keepdim=True) + 1e-8)

    P = (word_precision * hyp_idf).sum(dim=1)  
    R = (word_recall * ref_idf).sum(dim=1)       
    F = 2 * P * R / (P + R + 1e-8)               

    return P, R, F

def evaluate_F1(ref_text, hyp_text, max_length=2048, use_idf=True):
    ref_encoding = tokenizer(ref_text, padding="longest", truncation=True, max_length=max_length, return_tensors="pt")
    hyp_encoding = tokenizer(hyp_text, padding="longest", truncation=True, max_length=max_length, return_tensors="pt")
    
    with torch.no_grad():
        ref_outputs = model(**ref_encoding)
        hyp_outputs = model(**hyp_encoding)
    
    ref_embeddings = ref_outputs.last_hidden_state  
    hyp_embeddings = hyp_outputs.last_hidden_state  

    ref_mask = ref_encoding.attention_mask 
    hyp_mask = hyp_encoding.attention_mask 
    
    ref_idf = torch.ones_like(ref_mask, dtype=torch.float)
    hyp_idf = torch.ones_like(hyp_mask, dtype=torch.float)
    

    P, R, F = greedy_cos_idf(ref_embeddings, ref_mask, ref_idf,
                             hyp_embeddings, hyp_mask, hyp_idf,
                             all_layers=False)

    return F.item()

def calculate_average_bert_f1(file_pairs):
    f1_scores = []
    per_file = {}
    total_files = len(file_pairs)

    for idx, (gen_file_path, gt_file_path) in enumerate(file_pairs, start=1):
        gen_df = pd.read_csv(gen_file_path)
        gen_days = set(gen_df['DAY'].tolist())
        gen_text = " ".join(gen_df['TEXT'].astype(str).tolist())
        gt_text = read_ground_truth_text(gt_file_path, days=gen_days)
        file_id = os.path.basename(gen_file_path).split("_")[1].replace(".csv", "")

        print(
            f"    SapBERT [{idx}/{total_files}] {os.path.basename(gen_file_path)}",
            flush=True,
        )
        if is_empty_text(gen_text) or is_empty_text(gt_text):
            print(
                f"    [WARN] Empty text, assign SapBERT=0: "
                f"{os.path.basename(gen_file_path)}",
                flush=True,
            )
            f1_scores.append(0.0)
            per_file[file_id] = 0.0
            continue

        f1_score = evaluate_F1(gt_text, gen_text)
        f1_scores.append(f1_score)
        per_file[file_id] = float(f1_score)

    if f1_scores:
        return (np.mean(f1_scores), np.std(f1_scores)), per_file
    else:
        return (0.0, 0.0), {}

# def extract_cuis_with_filter(text, semantic_types):
#     matches = quickumls.match(text, best_match=True, ignore_syntax=False)
#     cuis = set()
#     for match in matches:
#         for entry in match:
#             if any(semtype in entry["semtypes"] for semtype in semantic_types):
#                 cuis.add(entry["cui"])
#     return cuis

# def calculate_cui_metrics(pred_cuis, gold_cuis):
#     intersection = pred_cuis.intersection(gold_cuis)
#     precision = len(intersection) / len(pred_cuis) if pred_cuis else 0.0
#     recall = len(intersection) / len(gold_cuis) if gold_cuis else 0.0
#     f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
#     return precision, recall, f1

# def calculate_cui_f1(generated_dir, ground_truth_dir):
#     f1_scores = []
#
#     for gen_filename in os.listdir(generated_dir):
#         if not gen_filename.startswith("genpns"):
#             continue
#
#         file_id = gen_filename.split("_")[1].replace(".csv", "")
#         gt_filename = f"gt_{file_id}.csv"
#
#         gen_file_path = os.path.join(generated_dir, gen_filename)
#         gt_file_path = os.path.join(ground_truth_dir, gt_filename)
#
#         gen_text = read_generated_text(gen_file_path)
#         gt_text = read_ground_truth_text(gt_file_path)
#
#         gen_cuis = extract_cuis_with_filter(gen_text, SEMANTIC_TYPES)
#         gt_cuis = extract_cuis_with_filter(gt_text, SEMANTIC_TYPES)
#
#         _, _, f1 = calculate_cui_metrics(gen_cuis, gt_cuis)
#         f1_scores.append(f1)
#
#     if f1_scores:
#         return (np.mean(f1_scores), np.std(f1_scores))
#     else:
#         return (0.0, 0.0)

def main():
    parser = argparse.ArgumentParser(description="Evaluate assessment and plan generation.")
    parser.add_argument("--gen_dir", type=str, required=True, help="Path to generated A&P.")
    parser.add_argument("--gt_dir", type=str, required=True, help="Path to ground truth A&P.")
    parser.add_argument("--score-dir", type=str, default=None,
                        help="Optional directory to save score JSON files.")
    args = parser.parse_args()

    import json

    all_rouge = {}
    all_sapbert = {}
    all_per_file = {}

    # Evaluate each method and print scores
    for method in ['method-1', 'method1', 'method2']:
        method_dir = os.path.join(args.gen_dir, method)
        if not os.path.isdir(method_dir):
            print(f"Evaluating -  {method}: [SKIP] directory not found\n")
            continue
        print(f"Evaluating -  {method}:")
        file_pairs = collect_file_pairs(method_dir, args.gt_dir)
        print(f"  Matched files: {len(file_pairs)}", flush=True)

        if not file_pairs:
            print("  [WARN] No matched files, skip.\n", flush=True)
            continue

        print("  [1/2] Start ROUGE-L", flush=True)
        (rouge_mean, rouge_std), rouge_per_file = calculate_rouge_l_f1(file_pairs)
        print("  [1/2] ROUGE-L done", flush=True)

        print("  [2/2] Start SapBERT", flush=True)
        (bert_mean, bert_std), bert_per_file = calculate_average_bert_f1(file_pairs)
        print("  [2/2] SapBERT done", flush=True)

        print(f"  Average ROUGE-L F1 Score:  {rouge_mean * 100:.2f} ± {rouge_std * 100:.2f}")
        print(f"  Average SapBERT F1 Score:  {bert_mean * 100:.2f} ± {bert_std * 100:.2f}\n")

        all_rouge[method] = {"mean": float(rouge_mean), "std": float(rouge_std)}
        all_sapbert[method] = {"mean": float(bert_mean), "std": float(bert_std)}

        # Merge per-file: rouge_l + sapbert per patient
        for pid in set(list(rouge_per_file.keys()) + list(bert_per_file.keys())):
            if method not in all_per_file:
                all_per_file[method] = {}
            all_per_file[method][pid] = {
                "rouge_l": rouge_per_file.get(pid, None),
                "sapbert": bert_per_file.get(pid, None),
            }

    # Compute total score (macro-average across valid methods)
    rouge_means = [v["mean"] for v in all_rouge.values() if v["mean"] > 0 or True]
    rouge_total = float(np.mean(rouge_means)) if rouge_means else 0.0
    bert_means = [v["mean"] for v in all_sapbert.values()]
    bert_total = float(np.mean(bert_means)) if bert_means else 0.0

    total_json = {
        "rouge_l": {"mean": rouge_total},
        "sapbert": {"mean": bert_total},
    }

    print(f"Total ROUGE-L (macro avg across methods): {rouge_total * 100:.2f}")
    print(f"Total SapBERT (macro avg across methods): {bert_total * 100:.2f}")

    # Save scores if score-dir provided
    if args.score_dir:
        os.makedirs(args.score_dir, exist_ok=True)
        scores = {
            "rouge_l": all_rouge,
            "sapbert": all_sapbert,
            "per_file": all_per_file,
            "total": total_json,
        }
        for key, data in scores.items():
            path = os.path.join(args.score_dir, f"{key}.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"\nScores saved to: {args.score_dir}")

if __name__ == "__main__":
    main()
