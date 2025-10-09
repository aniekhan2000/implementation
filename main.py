#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FLGuardian Modular — Main Script (Enhanced Validation)
------------------------------------------------------
Runs the full federated learning pipeline:
- Data loading
- Local training (with optional malicious clients)
- DP noise addition
- Layer-wise & client-level analysis
- Aggregation and evaluation
- Per-round + overall validation metrics
"""

import os, sys, time, copy, numpy as np, torch

# Ensure modules are found when running from Colab
sys.path.append('/content')

from config import CFG, device
from model.smallcnn import SmallCNN
from data.loader import make_loaders
from utils.dp_utils import clip_and_noise
from utils.metrics import evaluate
from utils.ema_tracker import EMA
from analysis.layer_analysis import layer_wise_analysis
from analysis.cross_layer import cross_layer_cka
from analysis.client_analysis import client_level_analysis
from aggregation.aggregator import aggregate_updates


# -------------------- Local Training --------------------
def local_train(model, loader, epochs, lr, device):
    """Each client trains locally for a few epochs and returns model delta."""
    import torch.nn as nn
    model = copy.deepcopy(model)
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    before = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    # Return difference (delta)
    return {k: model.state_dict()[k] - before[k] for k in before}


# -------------------- Simple Poisoning --------------------
def poison(update, scale=3.0):
    """Reverse updates to simulate malicious clients."""
    return {k: -scale * v for k, v in update.items()}


# -------------------- Main Federated Run --------------------
def run():
    print("📦 Preparing data loaders...")
    t0 = time.time()
    train_loaders, test_loader = make_loaders(
        CFG.num_clients, CFG.batch_size, CFG.iid, CFG.dirichlet_alpha
    )
    print(f"✅ Data ready ({time.time() - t0:.2f}s). Clients: {len(train_loaders)}")

    # Identify malicious clients
    n_mal = int(CFG.malicious_frac * CFG.num_clients)
    mal_clients = set(np.random.choice(range(CFG.num_clients), n_mal, replace=False))
    print("⚠️ Malicious clients:", sorted(list(mal_clients)))

    # Initialize global model
    model = SmallCNN().to(device)
    global_sd = copy.deepcopy(model.state_dict())

    # Initial evaluation
    init_acc = evaluate(model, test_loader, device)
    print(f"\nInitial Global Test Accuracy: {init_acc:.4f}")
    ema = EMA()

    # Lists for overall averages
    all_acc, all_prec, all_rec, all_f1 = [], [], [], []
    all_tp, all_fp, all_tn, all_fn = [], [], [], []

    # -------------------- Federated Rounds --------------------
    for rnd in range(1, CFG.rounds + 1):
        rnd_start = time.time()
        print(f"\n==================== ROUND {rnd} ====================")
        client_updates = []

        for cid in range(CFG.num_clients):
            client_start = time.time()
            print(f"→ Client {cid}: Training...", end=" ")

            base_model = copy.deepcopy(model)
            base_model.load_state_dict(global_sd)

            # Local training
            delta = local_train(base_model, train_loaders[cid], CFG.local_epochs, CFG.lr, device)

            # DP noise
            dp_delta = clip_and_noise(delta, CFG.dp_clip_norm, CFG.dp_noise_mult)

            # Optional poisoning
            if cid in mal_clients:
                dp_delta = poison(dp_delta)
                print("[MAL]", end=" ")

            client_updates.append(dp_delta)
            print(f"Done ({time.time() - client_start:.2f}s)")

        print(f"🧩 All clients finished ({time.time() - rnd_start:.2f}s). Running analysis...")

        # ---- Analysis Phase ----
        tA = time.time()
        benign_sets_by_layer, sim_layer, dist_layer, stab_layer, mean_update = layer_wise_analysis(
            global_sd, client_updates, ema, CFG.seed
        )
        print(f"✅ layer_wise_analysis done ({time.time() - tA:.2f}s)")

        # For debugging, skip CKA cross-layer consistency
        cka_dev = np.zeros(CFG.num_clients)
        print("⏭️ Skipped cross_layer_cka for debugging (cka_dev = zeros).")

        tC = time.time()
        labels_c, benign_c, trust = client_level_analysis(
            sim_layer, dist_layer, stab_layer, cka_dev, CFG
        )
        print(f"✅ client_level_analysis done ({time.time() - tC:.2f}s)")

        # ---- Aggregation ----
        print("🧮 Aggregating updates (blended)...")
        tAgg = time.time()
        aggregated = aggregate_updates(
            global_sd=global_sd,
            client_updates=client_updates,
            client_weights=trust,
            benign_sets_by_layer=benign_sets_by_layer,
            alpha=CFG.blend_alpha
        )
        print(f"✅ aggregate_updates done ({time.time() - tAgg:.2f}s)")

        # ---- Update global model ----
        if isinstance(aggregated, dict):
            for k in global_sd.keys():
                global_sd[k] = global_sd[k] + aggregated.get(k, 0)
            model.load_state_dict(global_sd)
        else:
            print("⚠️ Aggregation output not a dict — check aggregator return type.")

        # ---- Evaluate ----
        acc, prec, rec, f1, tp, fp, tn, fn = evaluate(model, test_loader, device, detailed=True)

        # Save round metrics
        all_acc.append(acc)
        all_prec.append(prec)
        all_rec.append(rec)
        all_f1.append(f1)
        all_tp.append(tp)
        all_fp.append(fp)
        all_tn.append(tn)
        all_fn.append(fn)

        print(f"📊 Round {rnd} Metrics:")
        print(f"    Accuracy:  {acc:.4f}")
        print(f"    Precision: {prec:.4f}")
        print(f"    Recall:    {rec:.4f}")
        print(f"    F1 Score:  {f1:.4f}")
        print(f"    TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")
        print(f"✅ Round {rnd} completed (took {time.time() - rnd_start:.2f}s)")

    # ---- Overall Average ----
    print("\n================= OVERALL RESULTS =================")
    print(f"Average Accuracy:  {np.mean(all_acc):.4f}")
    print(f"Average Precision: {np.mean(all_prec):.4f}")
    print(f"Average Recall:    {np.mean(all_rec):.4f}")
    print(f"Average F1 Score:  {np.mean(all_f1):.4f}")
    print(f"Avg TP: {np.mean(all_tp):.2f}, FP: {np.mean(all_fp):.2f}, TN: {np.mean(all_tn):.2f}, FN: {np.mean(all_fn):.2f}")
    print("===================================================")

    print("\n🎯 Training completed successfully!")


# -------------------- Main Entry --------------------
if __name__ == "__main__":
    run()
