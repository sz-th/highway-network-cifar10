import argparse
import os
import torch

from dataset import CharTokenizer, load_tiny_shakespeare
from model import GPT2, GPT2Config, count_parameters
from train import (
    benchmark_inference,
    estimate_loss,
    generate_paper_attention_figures,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./results/gpt2_custom_best.pt",
    )
    parser.add_argument("--compare-both", action="store_true")
    parser.add_argument("--save-attention-plots", action="store_true")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--prompt", type=str, default="ROMEO:\n")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model_from_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = GPT2Config(**ckpt["config"])
    model = GPT2(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tokenizer = CharTokenizer.from_state_dict(ckpt["tokenizer"])
    return model, config, tokenizer, ckpt


def evaluate_checkpoint(ckpt_path, train_data, val_data, args, device):
    model, config, tokenizer, ckpt = load_model_from_checkpoint(ckpt_path, device)
    use_amp = device.type == "cuda"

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
    inf_bench = benchmark_inference(
        model,
        block_size=config.block_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )

    if args.save_attention_plots and config.attention_type == "custom":
        generate_paper_attention_figures(model, tokenizer, args.output_dir, device)

    set_seed(args.seed)
    prompt_ids = torch.tensor(
        [tokenizer.encode(args.prompt)], dtype=torch.long, device=device
    )
    gen_ids = model.generate(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )
    generated_text = tokenizer.decode(gen_ids[0])

    gpu_name = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print("=" * 85)
    print(f"Checkpoint: {ckpt_path} (iter {ckpt.get('iteration', '?')}) | Device: {device}{gpu_name}")
    print(
        f"GPT-2 ({config.attention_type}) | N={config.n_layer}, d_model={config.n_embd}, "
        f"d_ff={config.d_ff}, h={config.n_head}, d_k={config.d_k}, d_v={config.d_v}, "
        f"PE={config.pos_encoding} | Params: {count_parameters(model):,}"
    )
    print(
        f"Train Loss: {metrics['train']['loss']:.4f} | BPC: {metrics['train']['bpc']:.3f} | "
        f"PPL: {metrics['train']['perplexity']:.2f} | Acc: {metrics['train']['accuracy']:.2f}%"
    )
    print(
        f"Val Loss  : {metrics['val']['loss']:.4f} | BPC: {metrics['val']['bpc']:.3f} | "
        f"PPL: {metrics['val']['perplexity']:.2f} | Acc: {metrics['val']['accuracy']:.2f}%"
    )
    print(
        f"Autoregressive inference ({args.max_new_tokens} tokens): "
        f"{inf_bench['avg_seconds']:.3f}s ({inf_bench['tokens_per_sec']:.1f} tokens/sec)"
    )
    print("-" * 85)
    print("Generated text sample:")
    print("-" * 85)
    print(generated_text)
    print("=" * 85)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data, val_data, _, _ = load_tiny_shakespeare(args.data_dir)

    if args.compare_both:
        results_dir = os.path.dirname(args.checkpoint) or "./results"
        for attn in ["custom", "builtin"]:
            path = os.path.join(results_dir, f"gpt2_{attn}_best.pt")
            if os.path.exists(path):
                evaluate_checkpoint(path, train_data, val_data, args, device)
    else:
        evaluate_checkpoint(args.checkpoint, train_data, val_data, args, device)


if __name__ == "__main__":
    main()
