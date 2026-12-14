import argparse
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as patches
import numpy as np
import torch

from dataset import get_batch, load_tiny_shakespeare
from model import (
    GPT2,
    GPT2Config,
    PAPER_TABLE3_VARIATIONS,
    build_paper_config,
    count_parameters,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters, device, use_amp):
    model.eval()
    out = {}
    for split, data_tensor in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        correct = 0
        total = 0
        for k in range(eval_iters):
            x, y = get_batch(data_tensor, block_size, batch_size, device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, loss = model(x, y, label_smoothing=0.0)
            losses[k] = loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += y.numel()
        avg_loss = losses.mean().item()
        out[split] = {
            "loss": avg_loss,
            "perplexity": math.exp(min(avg_loss, 20.0)),
            "bpc": avg_loss / math.log(2.0),
            "accuracy": 100.0 * correct / total,
        }
    model.train()
    return out


def get_lr(it, max_iters, warmup_iters, learning_rate, min_lr, schedule="cosine", d_model=512):
    if schedule == "noam":
        step = max(1, it)
        return learning_rate * (d_model ** -0.5) * min(step ** -0.5, step * (warmup_iters ** -1.5))
    if it < warmup_iters:
        return learning_rate * (it + 1) / max(1, warmup_iters)
    if it > max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def configure_optimizer(model, weight_decay, learning_rate, betas, eps=1e-9):
    decay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, eps=eps)


@torch.no_grad()
def benchmark_inference(model, block_size, max_new_tokens, device, num_runs=3):
    model.eval()
    prompt = torch.zeros((1, 16), dtype=torch.long, device=device)
    _ = model.generate(prompt, max_new_tokens=16, temperature=1.0, top_k=40)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(num_runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    avg_time = float(np.mean(times))
    return {
        "max_new_tokens": max_new_tokens,
        "block_size": block_size,
        "avg_seconds": avg_time,
        "tokens_per_sec": max_new_tokens / avg_time,
    }


def save_single_plots(history, attention_type, output_path):
    iters = [h["iteration"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_ppl = [h["train_ppl"] for h in history]
    val_ppl = [h["val_ppl"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(iters, train_loss, linestyle="--", label="Train loss")
    axes[0].plot(iters, val_loss, linewidth=2.0, label="Val loss")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title(f"GPT-2 ({attention_type}) on Tiny Shakespeare: Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(iters, train_ppl, linestyle="--", label="Train perplexity")
    axes[1].plot(iters, val_ppl, linewidth=2.0, label="Val perplexity")
    axes[1].axhline(4.92, color="gray", linestyle=":", linewidth=1.2, label="Paper Base PPL (4.92)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_title(f"GPT-2 ({attention_type}) on Tiny Shakespeare: Perplexity")
    axes[1].set_ylim(0, min(25.0, max(val_ppl[1:]) + 2.0 if len(val_ppl) > 1 else 25.0))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_comparison_plots(results_dict, output_path):
    custom_hist = results_dict["custom"]["history"]
    builtin_hist = results_dict["builtin"]["history"]

    iters_c = [h["iteration"] for h in custom_hist]
    iters_b = [h["iteration"] for h in builtin_hist]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(iters_c, [h["train_loss"] for h in custom_hist], color="#1f77b4", linestyle="--", alpha=0.7, label="Custom - Train")
    axes[0].plot(iters_c, [h["val_loss"] for h in custom_hist], color="#1f77b4", linewidth=2.0, label="Custom - Val")
    axes[0].plot(iters_b, [h["train_loss"] for h in builtin_hist], color="#ff7f0e", linestyle="--", alpha=0.7, label="Built-in - Train")
    axes[0].plot(iters_b, [h["val_loss"] for h in builtin_hist], color="#ff7f0e", linewidth=2.0, label="Built-in - Val")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Loss Comparison (Custom vs Built-in MHA)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(iters_c, [h["val_ppl"] for h in custom_hist], color="#1f77b4", linewidth=2.0, label="Custom Val PPL")
    axes[1].plot(iters_b, [h["val_ppl"] for h in builtin_hist], color="#ff7f0e", linewidth=2.0, label="Built-in Val PPL")
    axes[1].axhline(4.92, color="gray", linestyle=":", linewidth=1.2, label="Paper Table 3 Base PPL (4.92)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Validation Perplexity")
    axes[1].set_title("Validation Perplexity (Custom vs Built-in)")
    axes[1].set_ylim(0, 15.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    labels = ["Custom MHA", "PyTorch Built-in MHA"]
    train_tps = [
        results_dict["custom"]["tokens_per_sec"] / 1e3,
        results_dict["builtin"]["tokens_per_sec"] / 1e3,
    ]
    inf_tps = [
        results_dict["custom"]["inference_benchmark"]["tokens_per_sec"],
        results_dict["builtin"]["inference_benchmark"]["tokens_per_sec"],
    ]

    x = np.arange(len(labels))
    width = 0.35
    ax2 = axes[2]
    ax2_r = ax2.twinx()

    bars1 = ax2.bar(x - width / 2, train_tps, width, color="#2ca02c", alpha=0.85, label="Train (k tok/s)")
    bars2 = ax2_r.bar(x + width / 2, inf_tps, width, color="#9467bd", alpha=0.85, label="Inference (tok/s)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Training Throughput (k tokens / sec)", color="#2ca02c")
    ax2_r.set_ylabel("Autoregressive Inference (tokens / sec)", color="#9467bd")
    ax2.set_title("Speed Comparison: Training & Inference")
    ax2.grid(True, axis="y", alpha=0.3)

    for b in bars1:
        ax2.annotate(
            f"{b.get_height():.1f}k",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for b in bars2:
        ax2_r.annotate(
            f"{b.get_height():.0f}",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax2.set_ylim(0, max(train_tps) * 1.25)
    ax2_r.set_ylim(0, max(inf_tps) * 1.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_table3_plots(variations_results, output_path):
    names = list(variations_results.keys())
    ppls = [variations_results[k]["best_val_perplexity"] for k in names]
    bpcs = [variations_results[k]["best_val_bpc"] for k in names]
    params_m = [variations_results[k]["parameters"] / 1e6 for k in names]

    fig, axes = plt.subplots(1, 2, figsize=(15, max(5.5, 0.38 * len(names))))
    y_pos = np.arange(len(names))

    bars1 = axes[0].barh(y_pos, ppls, color="#1f77b4", alpha=0.85)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontfamily="monospace", fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Best Validation Perplexity (lower is better)")
    axes[0].set_title("Paper Table 3 Model Variations: Validation Perplexity")
    axes[0].grid(True, axis="x", alpha=0.3)
    for bar, bpc in zip(bars1, bpcs):
        axes[0].text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.2f} (BPC {bpc:.2f})",
            va="center",
            fontsize=8,
        )

    bars2 = axes[1].barh(y_pos, params_m, color="#ff7f0e", alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names, fontfamily="monospace", fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Parameters (Millions)")
    axes[1].set_title("Paper Table 3 Model Variations: Parameter Count (M)")
    axes[1].grid(True, axis="x", alpha=0.3)
    for bar in bars2:
        axes[1].text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.2f}M",
            va="center",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def draw_bipartite_attention(
    ax,
    tokens,
    attn_matrix,
    query_indices,
    head_indices,
    head_colors,
    title,
    threshold=0.04,
):
    n = len(tokens)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.8, n - 0.2)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)

    for i, tok in enumerate(tokens):
        disp = tok.replace("\n", "\\n")
        if disp == " ":
            disp = "␣"
        is_query = i in query_indices
        weight = "bold" if is_query else "normal"
        color = "#d62728" if is_query else "#111111"
        ax.text(-0.04, i, disp, ha="right", va="center", fontsize=8.5, fontfamily="monospace", fontweight=weight, color=color)
        ax.text(1.04, i, disp, ha="left", va="center", fontsize=8.5, fontfamily="monospace")
        if is_query:
            rect = patches.FancyBboxPatch(
                (-0.28, i - 0.38),
                0.25,
                0.76,
                boxstyle="round,pad=0.05",
                linewidth=0.8,
                edgecolor="#d62728",
                facecolor="#ffe6e6",
                alpha=0.7,
            )
            ax.add_patch(rect)

    for h_idx, color in zip(head_indices, head_colors):
        mat = attn_matrix[h_idx]
        for q_i in query_indices:
            for k_j in range(q_i + 1):
                w = float(mat[q_i, k_j])
                if w < threshold:
                    continue
                alpha = min(0.95, max(0.12, w * 1.4))
                lw = 0.6 + 3.8 * w
                verts = [(0.0, q_i), (0.42, q_i), (0.58, k_j), (1.0, k_j)]
                codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
                path = Path(verts, codes)
                patch = patches.PathPatch(
                    path,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=lw,
                    alpha=alpha,
                )
                ax.add_patch(patch)


def generate_paper_attention_figures(model, tokenizer, output_dir, device):
    model.eval()
    text_sample = "ROMEO:\nShall I hear more, or shall I speak at this?"
    ids = tokenizer.encode(text_sample)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    attn_maps = model.get_attention_maps(x)

    layer_idx = min(4, len(attn_maps) - 1)
    layer5_attn = attn_maps[layer_idx][0].numpy()
    num_heads = layer5_attn.shape[0]
    tokens = [tokenizer.itos[i] for i in ids]

    sub_len = min(26, len(tokens))
    sub_tokens = tokens[:sub_len]
    sub_attn = layer5_attn[:, :sub_len, :sub_len]

    cmap = plt.get_cmap("tab10")
    all_heads = list(range(num_heads))
    all_colors = [cmap(i % 10) for i in all_heads]

    q_idx_fig3 = min(18, sub_len - 1)
    fig3, axes3 = plt.subplots(1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
    draw_bipartite_attention(
        axes3[0],
        sub_tokens,
        sub_attn,
        query_indices=[q_idx_fig3],
        head_indices=all_heads,
        head_colors=all_colors,
        title=f"Paper Fig. 3 style: Layer {layer_idx + 1} of {len(attn_maps)} – All {num_heads} heads from token '{sub_tokens[q_idx_fig3]}' (pos {q_idx_fig3})",
        threshold=0.03,
    )
    head_profile = sub_attn[:, q_idx_fig3, : q_idx_fig3 + 1]
    im3 = axes3[1].imshow(head_profile, aspect="auto", cmap="viridis")
    axes3[1].set_yticks(range(num_heads))
    axes3[1].set_yticklabels([f"Head {h + 1}" for h in range(num_heads)])
    axes3[1].set_xticks(range(q_idx_fig3 + 1))
    axes3[1].set_xticklabels([t.replace("\n", "\\n") for t in sub_tokens[: q_idx_fig3 + 1]], rotation=45, fontfamily="monospace")
    axes3[1].set_xlabel("Attended Key Positions (<= Query Position)")
    axes3[1].set_title(f"Attention Distribution Across {num_heads} Heads for Query Position {q_idx_fig3}")
    plt.colorbar(im3, ax=axes3[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig3_path = os.path.join(output_dir, "figure3_long_distance_attention.png")
    plt.savefig(fig3_path, dpi=150)
    plt.close(fig3)

    h5 = min(4, num_heads - 1)
    h6 = min(5, num_heads - 1)
    fig4, axes4 = plt.subplots(1, 3, figsize=(15, 6.2))
    draw_bipartite_attention(
        axes4[0],
        sub_tokens[:18],
        sub_attn[:, :18, :18],
        query_indices=list(range(18)),
        head_indices=[h5],
        head_colors=["#9467bd"],
        title=f"Paper Fig. 4 (Top): Full Self-Attention\nLayer {layer_idx + 1}, Head {h5 + 1}",
        threshold=0.14,
    )
    draw_bipartite_attention(
        axes4[1],
        sub_tokens[:18],
        sub_attn[:, :18, :18],
        query_indices=[13, 17],
        head_indices=[h5, h6],
        head_colors=["#9467bd", "#d62728"],
        title=f"Paper Fig. 4 (Bottom): Isolated Attentions\nHeads {h5 + 1} & {h6 + 1} from pronoun 'I'",
        threshold=0.04,
    )
    im4 = axes4[2].imshow(sub_attn[h5, :18, :18], cmap="magma", vmin=0.0, vmax=0.6)
    axes4[2].set_xticks(range(18))
    axes4[2].set_yticks(range(18))
    tok_labels_18 = [t.replace("\n", "\\n") for t in sub_tokens[:18]]
    axes4[2].set_xticklabels(tok_labels_18, rotation=45, fontfamily="monospace", fontsize=8)
    axes4[2].set_yticklabels(tok_labels_18, fontfamily="monospace", fontsize=8)
    axes4[2].set_title(f"Sharp Causal Attention Matrix (Head {h5 + 1})")
    axes4[2].set_xlabel("Key token")
    axes4[2].set_ylabel("Query token")
    plt.colorbar(im4, ax=axes4[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig4_path = os.path.join(output_dir, "figure4_anaphora_heads.png")
    plt.savefig(fig4_path, dpi=150)
    plt.close(fig4)

    h1, h2 = 0, min(2, num_heads - 1)
    fig5, axes5 = plt.subplots(1, 2, figsize=(13, 6.2))
    draw_bipartite_attention(
        axes5[0],
        sub_tokens[:20],
        sub_attn[:, :20, :20],
        query_indices=list(range(6, 20)),
        head_indices=[h1],
        head_colors=["#2ca02c"],
        title=f"Paper Fig. 5 (Top): Layer {layer_idx + 1}, Head {h1 + 1}\n(Local / Previous-Character Structure)",
        threshold=0.12,
    )
    draw_bipartite_attention(
        axes5[1],
        sub_tokens[:20],
        sub_attn[:, :20, :20],
        query_indices=list(range(6, 20)),
        head_indices=[h2],
        head_colors=["#1f77b4"],
        title=f"Paper Fig. 5 (Bottom): Layer {layer_idx + 1}, Head {h2 + 1}\n(Word-Boundary / Clause Structure)",
        threshold=0.12,
    )
    plt.tight_layout()
    fig5_path = os.path.join(output_dir, "figure5_sentence_structure_heads.png")
    plt.savefig(fig5_path, dpi=150)
    plt.close(fig5)

    return [fig3_path, fig4_path, fig5_path]


def train_single_variant(
    attention_type,
    args,
    train_data,
    val_data,
    tokenizer,
    device,
    override_config=None,
    override_label_smoothing=None,
    save_prefix=None,
):
    set_seed(args.seed)
    use_amp = (not args.no_amp) and device.type == "cuda"

    if override_config is not None and isinstance(override_config, GPT2Config):
        config = override_config
    else:
        cfg_kwargs = dict(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            d_ff=args.d_ff,
            d_k=args.d_k if args.d_k is not None else (args.n_embd // args.n_head),
            d_v=args.d_v if args.d_v is not None else (args.n_embd // args.n_head),
            dropout=args.dropout,
            bias=True,
            attention_type=attention_type,
            pos_encoding=args.pos_encoding,
            activation=args.activation,
            norm_order=args.norm_order,
            scale_embeddings=args.scale_embeddings,
        )
        if override_config is not None:
            cfg_kwargs.update(override_config)
        config = GPT2Config(**cfg_kwargs)

    label_smoothing = (
        override_label_smoothing
        if override_label_smoothing is not None
        else args.label_smoothing
    )

    model = GPT2(config).to(device)
    num_params = count_parameters(model)
    gpu_name = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""

    prefix = save_prefix or f"gpt2_{attention_type}"
    print("=" * 92)
    print(
        f"Training [{prefix}] | Device: {device}{gpu_name} (AMP: {use_amp}) | "
        f"Attention: {config.attention_type} | "
        f"N={config.n_layer}, d_model={config.n_embd}, d_ff={config.d_ff}, h={config.n_head}, "
        f"d_k={config.d_k}, d_v={config.d_v}, P_drop={config.dropout}, eps_ls={label_smoothing}, "
        f"PE={config.pos_encoding} | Params: {num_params:,} ({num_params / 1e6:.2f}M)"
    )
    print("=" * 92)

    optimizer = configure_optimizer(
        model,
        weight_decay=args.weight_decay,
        learning_rate=args.lr,
        betas=(0.9, 0.98),
        eps=1e-9,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_val_loss = float("inf")
    best_iter = 0
    start_iter = 0
    pure_train_time = 0.0

    best_ckpt_path = os.path.join(args.output_dir, f"{prefix}_best.pt")
    last_ckpt_path = os.path.join(args.output_dir, f"{prefix}_last.pt")

    if args.resume is not None and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = ckpt["iteration"]
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        best_iter = ckpt.get("best_iter", 0)
        history = ckpt.get("history", [])
        pure_train_time = ckpt.get("pure_train_time", 0.0)
        print(f"Resumed from {args.resume} at iteration {start_iter}")

    wall_start = time.perf_counter()
    model.train()

    for iteration in range(start_iter + 1, args.max_iters + 1):
        lr = get_lr(
            iteration,
            args.max_iters,
            args.warmup_iters,
            args.lr,
            args.min_lr,
            schedule=args.lr_schedule,
            d_model=config.n_embd,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_t0 = time.perf_counter()

        x, y = get_batch(train_data, config.block_size, args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            _, loss = model(x, y, label_smoothing=label_smoothing)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()
        pure_train_time += time.perf_counter() - step_t0

        if iteration == 1 or iteration % args.eval_interval == 0 or iteration == args.max_iters:
            metrics = estimate_loss(
                model,
                train_data,
                val_data,
                config.block_size,
                args.batch_size,
                args.eval_iters,
                device,
                use_amp,
            )
            train_m = metrics["train"]
            val_m = metrics["val"]

            tokens_processed = iteration * args.batch_size * config.block_size
            tokens_per_sec = tokens_processed / max(pure_train_time, 1e-6)
            ms_per_iter = 1000.0 * pure_train_time / max(iteration, 1)

            record = {
                "iteration": iteration,
                "lr": lr,
                "train_loss": train_m["loss"],
                "train_ppl": train_m["perplexity"],
                "train_bpc": train_m["bpc"],
                "train_acc": train_m["accuracy"],
                "val_loss": val_m["loss"],
                "val_ppl": val_m["perplexity"],
                "val_bpc": val_m["bpc"],
                "val_acc": val_m["accuracy"],
                "pure_train_time": pure_train_time,
                "ms_per_iter": ms_per_iter,
                "tokens_per_sec": tokens_per_sec,
            }
            history.append(record)

            if val_m["loss"] < best_val_loss:
                best_val_loss = val_m["loss"]
                best_iter = iteration
                torch.save(
                    {
                        "iteration": iteration,
                        "model_state_dict": model.state_dict(),
                        "config": vars(config),
                        "tokenizer": tokenizer.state_dict(),
                        "best_val_loss": best_val_loss,
                        "best_val_bpc": val_m["bpc"],
                        "best_val_ppl": val_m["perplexity"],
                        "best_val_acc": val_m["accuracy"],
                        "args": vars(args),
                    },
                    best_ckpt_path,
                )

            print(
                f"Iter {iteration:4d}/{args.max_iters} | LR {lr:.5f} | "
                f"Train loss {train_m['loss']:.4f} (PPL {train_m['perplexity']:.2f}) | "
                f"Val loss {val_m['loss']:.4f} (BPC {val_m['bpc']:.3f}, PPL {val_m['perplexity']:.2f}, Acc {val_m['accuracy']:.1f}%) | "
                f"{ms_per_iter:.1f} ms/it ({tokens_per_sec / 1e3:.1f}k tok/s)",
                flush=True,
            )

    total_wall_time = time.perf_counter() - wall_start

    torch.save(
        {
            "iteration": args.max_iters,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": vars(config),
            "tokenizer": tokenizer.state_dict(),
            "best_val_loss": best_val_loss,
            "best_iter": best_iter,
            "pure_train_time": pure_train_time,
            "history": history,
            "args": vars(args),
        },
        last_ckpt_path,
    )

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    inf_bench = benchmark_inference(
        model,
        block_size=config.block_size,
        max_new_tokens=args.sample_tokens,
        device=device,
    )

    prompt_str = "ROMEO:\n"
    prompt_ids = torch.tensor([tokenizer.encode(prompt_str)], dtype=torch.long, device=device)
    set_seed(args.seed)
    gen_ids = model.generate(
        prompt_ids,
        max_new_tokens=args.sample_tokens,
        temperature=0.8,
        top_k=40,
    )
    generated_sample = tokenizer.decode(gen_ids[0])

    total_tokens = args.max_iters * args.batch_size * config.block_size
    summary = {
        "prefix": prefix,
        "attention_type": attention_type,
        "parameters": num_params,
        "config": vars(config),
        "label_smoothing": label_smoothing,
        "best_iteration": best_iter,
        "best_val_loss": best_val_loss,
        "best_val_bpc": best_val_loss / math.log(2.0),
        "best_val_perplexity": math.exp(best_val_loss),
        "best_val_accuracy": best_ckpt["best_val_acc"],
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "final_val_bpc": history[-1]["val_bpc"],
        "final_val_perplexity": history[-1]["val_ppl"],
        "final_val_accuracy": history[-1]["val_acc"],
        "pure_train_seconds": pure_train_time,
        "total_wall_seconds": total_wall_time,
        "ms_per_iter": 1000.0 * pure_train_time / args.max_iters,
        "tokens_per_sec": total_tokens / pure_train_time,
        "inference_benchmark": inf_bench,
        "generated_sample": generated_sample,
        "history": history,
    }

    with open(
        os.path.join(args.output_dir, f"history_{prefix}.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    save_single_plots(
        history,
        prefix,
        os.path.join(args.output_dir, f"training_curves_{prefix}.png"),
    )

    with open(
        os.path.join(args.output_dir, f"sample_{prefix}.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(generated_sample)

    if attention_type == "custom" and (save_prefix is None or save_prefix == "table3_base"):
        generate_paper_attention_figures(model, tokenizer, args.output_dir, device)

    print("-" * 92)
    print(
        f"[{prefix.upper()}] Finished | Pure train: {pure_train_time:.2f}s "
        f"({summary['ms_per_iter']:.2f} ms/it, {summary['tokens_per_sec'] / 1e3:.1f}k tok/s) | "
        f"Inference: {inf_bench['tokens_per_sec']:.1f} tok/s | "
        f"Best Val Loss: {best_val_loss:.4f} (BPC: {summary['best_val_bpc']:.3f}, PPL: {summary['best_val_perplexity']:.2f}) at iter {best_iter}"
    )
    return summary


def run_table3_suite(args, train_data, val_data, tokenizer, device):
    if args.table3 == "all":
        keys = list(PAPER_TABLE3_VARIATIONS.keys())
    elif args.table3 in ["(A)", "(B)", "(C)", "(D)", "(E)"]:
        keys = ["base"] + [
            k for k, v in PAPER_TABLE3_VARIATIONS.items() if v["group"] == args.table3
        ]
    else:
        keys = [k.strip() for k in args.table3.split(",") if k.strip()]

    results = {}
    for var_name in keys:
        cfg, ls, spec = build_paper_config(
            variation_name=var_name,
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            attention_type="custom",
            activation=args.activation,
            norm_order=args.norm_order,
            scale_embeddings=args.scale_embeddings,
        )
        summary = train_single_variant(
            attention_type="custom",
            args=args,
            train_data=train_data,
            val_data=val_data,
            tokenizer=tokenizer,
            device=device,
            override_config=cfg,
            override_label_smoothing=ls,
            save_prefix=f"table3_{var_name}",
        )
        summary["table3_spec"] = spec
        results[var_name] = summary

    with open(
        os.path.join(args.output_dir, "table3_variations.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    save_table3_plots(
        results, os.path.join(args.output_dir, "table3_variations.png")
    )

    print("\n" + "=" * 105)
    print("PAPER TABLE 3 VARIATIONS SUMMARY")
    print("=" * 105)
    print(
        f"{'Variation':14s} | {'N':>2s} | {'d_model':>7s} | {'d_ff':>5s} | {'h':>2s} | {'d_k':>3s} | {'d_v':>3s} | "
        f"{'P_drop':>6s} | {'eps_ls':>6s} | {'Val PPL':>7s} | {'Val BPC':>7s} | {'Params':>10s}"
    )
    print("-" * 105)
    for var_name, res in results.items():
        c = res["config"]
        print(
            f"{var_name:14s} | {c['n_layer']:2d} | {c['n_embd']:7d} | {c['d_ff']:5d} | {c['n_head']:2d} | "
            f"{c['d_k']:3d} | {c['d_v']:3d} | {c['dropout']:6.2f} | {res['label_smoothing']:6.2f} | "
            f"{res['best_val_perplexity']:7.2f} | {res['best_val_bpc']:7.3f} | {res['parameters']:10,d}"
        )
    print("=" * 105)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attention",
        type=str,
        choices=["custom", "builtin", "both"],
        default="both",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=list(PAPER_TABLE3_VARIATIONS.keys()),
        default=None,
    )
    parser.add_argument(
        "--table3",
        type=str,
        default=None,
        help="Run Table 3 variations from the paper: 'all', '(A)', '(B)', '(C)', '(D)', '(E)', or comma-separated keys",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--d-k", type=int, default=None)
    parser.add_argument("--d-v", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--pos-encoding", type=str, choices=["learned", "sinusoidal"], default="learned")
    parser.add_argument("--activation", type=str, choices=["gelu", "relu"], default="gelu")
    parser.add_argument("--norm-order", type=str, choices=["pre", "post"], default="pre")
    parser.add_argument("--scale-embeddings", action="store_true")
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--lr-schedule", type=str, choices=["cosine", "noam"], default="cosine")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-iters", type=int, default=3000)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--sample-tokens", type=int, default=400)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./results")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_data, val_data, tokenizer, file_path = load_tiny_shakespeare(args.data_dir)
    print(
        f"Loaded Tiny Shakespeare from {file_path} | "
        f"Total chars: {len(train_data) + len(val_data):,} | "
        f"Train: {len(train_data):,} | Val: {len(val_data):,} | "
        f"Vocab size: {tokenizer.vocab_size}"
    )

    if args.table3 is not None:
        run_table3_suite(args, train_data, val_data, tokenizer, device)
        return

    variants = ["custom", "builtin"] if args.attention == "both" else [args.attention]
    results = {}

    for attn_type in variants:
        if args.preset is not None:
            cfg, ls, _ = build_paper_config(
                variation_name=args.preset,
                vocab_size=tokenizer.vocab_size,
                block_size=args.block_size,
                attention_type=attn_type,
                activation=args.activation,
                norm_order=args.norm_order,
                scale_embeddings=args.scale_embeddings,
            )
            results[attn_type] = train_single_variant(
                attn_type,
                args,
                train_data,
                val_data,
                tokenizer,
                device,
                override_config=cfg,
                override_label_smoothing=ls,
            )
        else:
            results[attn_type] = train_single_variant(
                attn_type, args, train_data, val_data, tokenizer, device
            )

    if "custom" in results and "builtin" in results:
        c = results["custom"]
        b = results["builtin"]
        speedup_train = b["tokens_per_sec"] / c["tokens_per_sec"]
        speedup_inf = (
            b["inference_benchmark"]["tokens_per_sec"]
            / c["inference_benchmark"]["tokens_per_sec"]
        )

        comparison = {
            "dataset": {
                "total_chars": int(len(train_data) + len(val_data)),
                "train_chars": int(train_data.numel()),
                "val_chars": int(val_data.numel()),
                "vocab_size": tokenizer.vocab_size,
            },
            "training_speedup_builtin_over_custom": speedup_train,
            "inference_speedup_builtin_over_custom": speedup_inf,
            "custom": c,
            "builtin": b,
        }

        with open(
            os.path.join(args.output_dir, "history.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)

        save_comparison_plots(
            results, os.path.join(args.output_dir, "training_curves.png")
        )

        print("\n" + "=" * 92)
        print("COMPARISON SUMMARY: CUSTOM MHA vs PYTORCH BUILT-IN MHA")
        print("=" * 92)
        print(
            f"Custom MHA   | Pure train: {c['pure_train_seconds']:.2f}s ({c['ms_per_iter']:.2f} ms/it, {c['tokens_per_sec'] / 1e3:.1f}k tok/s) | "
            f"Best Val Loss: {c['best_val_loss']:.4f} (BPC {c['best_val_bpc']:.3f}, PPL {c['best_val_perplexity']:.2f}) | "
            f"Inference: {c['inference_benchmark']['tokens_per_sec']:.1f} tok/s"
        )
        print(
            f"Built-in MHA | Pure train: {b['pure_train_seconds']:.2f}s ({b['ms_per_iter']:.2f} ms/it, {b['tokens_per_sec'] / 1e3:.1f}k tok/s) | "
            f"Best Val Loss: {b['best_val_loss']:.4f} (BPC {b['best_val_bpc']:.3f}, PPL {b['best_val_perplexity']:.2f}) | "
            f"Inference: {b['inference_benchmark']['tokens_per_sec']:.1f} tok/s"
        )
        print(
            f"Speed ratio (Built-in / Custom): Training {speedup_train:.2f}x | Inference {speedup_inf:.2f}x"
        )


if __name__ == "__main__":
    main()
