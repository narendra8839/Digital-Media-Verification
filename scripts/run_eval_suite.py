"""Automated execution suite for reserved subset and multi-severity evaluations."""

import os
import sys
import json
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.evaluate_robustness import evaluate_checkpoint_robustness, compute_file_sha256
from scripts.evaluate_severity_curve import evaluate_severity_curves


def run_all():
    manifest = "data/full_splits/deepfake_test.json"
    
    tasks = [
        {
            "name": "Reserved Baseline",
            "checkpoint": "models/deepfake/checkpoint_full/best_model.pt",
            "output": "eval_results/reserved_baseline_robustness.json",
            "fake_class_idx": 1,
            "offset_real": 50,
            "offset_fake": 50,
        },
        {
            "name": "Reserved Candidate V2-B",
            "checkpoint": "models/deepfake/checkpoint_robust_v2b/best_model.pt",
            "output": "eval_results/reserved_candidate_v2b_robustness.json",
            "fake_class_idx": 1,
            "offset_real": 50,
            "offset_fake": 50,
        },
        {
            "name": "Reserved Candidate V3-A",
            "checkpoint": "models/deepfake/checkpoint_robust_v3a/best_model.pt",
            "output": "eval_results/reserved_candidate_v3a_robustness.json",
            "fake_class_idx": 0,
            "offset_real": 50,
            "offset_fake": 50,
        },
        {
            "name": "Reserved Candidate V3-B",
            "checkpoint": "models/deepfake/checkpoint_robust_v3b/best_model.pt",
            "output": "eval_results/reserved_candidate_v3b_robustness.json",
            "fake_class_idx": 0,
            "offset_real": 50,
            "offset_fake": 50,
        },
        {
            "name": "Reserved Candidate V3-C",
            "checkpoint": "models/deepfake/checkpoint_robust_v3c/best_model.pt",
            "output": "eval_results/reserved_candidate_v3c_robustness.json",
            "fake_class_idx": 0,
            "offset_real": 50,
            "offset_fake": 50,
        },
    ]

    print("\n" + "=" * 80)
    print("STEP 1: RESERVED COMPARISON SUBSET EVALUATION (OFFSET 50, N=100)")
    print("=" * 80)

    for t in tasks:
        print(f"\n>>> Running {t['name']}...")
        evaluate_checkpoint_robustness(
            test_manifest_path=manifest,
            checkpoint_path=t["checkpoint"],
            output_json_path=t["output"],
            max_frames=4,
            real_count=50,
            fake_count=50,
            offset_real=t["offset_real"],
            offset_fake=t["offset_fake"],
            fake_class_idx=t["fake_class_idx"],
            device="cuda"
        )

    print("\n" + "=" * 80)
    print("STEP 2: MULTI-SEVERITY DISTORTION CURVE: BASELINE vs CANDIDATE V3-A")
    print("=" * 80)

    base_ckpt = "models/deepfake/checkpoint_full/best_model.pt"
    cand_ckpt = "models/deepfake/checkpoint_robust_v3a/best_model.pt"
    sev_output = "eval_results/severity_curve_v3.json"

    print("Evaluating Baseline severity curve...")
    base_res, base_ids = evaluate_severity_curves(
        checkpoint_path=base_ckpt,
        test_manifest_path=manifest,
        real_count=50,
        fake_count=50,
        offset_real=0,
        offset_fake=0,
        max_frames=4,
        fake_class_idx=1,
        device="cuda"
    )

    print("Evaluating Candidate V3-A severity curve...")
    cand_res, cand_ids = evaluate_severity_curves(
        checkpoint_path=cand_ckpt,
        test_manifest_path=manifest,
        real_count=50,
        fake_count=50,
        offset_real=0,
        offset_fake=0,
        max_frames=4,
        fake_class_idx=0,
        device="cuda"
    )

    combined = {
        "metadata": {
            "evaluation_timestamp": datetime.now().isoformat(),
            "baseline_checkpoint": base_ckpt,
            "baseline_sha256": compute_file_sha256(base_ckpt),
            "baseline_fake_class_idx": 1,
            "candidate_checkpoint": cand_ckpt,
            "candidate_sha256": compute_file_sha256(cand_ckpt),
            "candidate_fake_class_idx": 0,
            "test_manifest": manifest,
            "test_manifest_sha256": compute_file_sha256(manifest),
            "total_videos_evaluated": len(base_ids),
            "class_distribution": {"real": 50, "fake": 50},
            "offset_real": 0,
            "offset_fake": 0,
            "evaluated_video_ids": base_ids,
            "sample_alignment_verified": (base_ids == cand_ids)
        },
        "baseline": base_res,
        "candidate": cand_res
    }

    os.makedirs(os.path.dirname(os.path.abspath(sev_output)), exist_ok=True)
    with open(sev_output, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    print(f"\nSaved severity curve results to: {sev_output}")
    print("\nALL INFERENCE EVALUATIONS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    run_all()
