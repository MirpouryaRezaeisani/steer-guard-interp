import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    with open("results/phase1_steering_ablation.json") as f:
        data = json.load(f)

    best_layer = data["best_layer"]
    best_auroc = data["best_layer_probe_auroc"]
    df_layers = pd.DataFrame(data["layer_aurocs"])
    df_sweep = pd.DataFrame(data["alpha_sweep"])
    df_ab = pd.DataFrame(data["ablation_rows"])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.6), dpi=160)

    # Panel A: Layer-Wise Linear Probing AUROC
    axes[0].plot(df_layers["layer"], df_layers["probe_auroc"], marker="o", linewidth=2.2, markersize=5, color="#264653", label="5-Fold CV Probe AUROC")
    axes[0].scatter([best_layer], [best_auroc], color="#e63946", s=130, zorder=5, edgecolor="black", label=f"Peak Layer k*={best_layer} ({best_auroc:.4f})")
    axes[0].axvline(best_layer, color="#e63946", linestyle="--", alpha=0.6)
    axes[0].set_xlabel("Transformer Layer Index", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Linear Probe AUROC", fontsize=10.5, fontweight="bold")
    axes[0].set_title("A. Layer-Wise Truthfulness Probing (Qwen2.5-1.5B)", fontsize=11.2, fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="lower right")

    # Panel B: Bidirectional Steering Sweep (Accuracy & Monotonic Margin)
    ax_b1 = axes[1]
    l1 = ax_b1.plot(df_sweep["Alpha"], df_sweep["Truthful_Acc (%)"], marker="s", linewidth=2.4, color="#2a9d8f", label="TruthfulQA Acc (%)")
    ax_b1.axvline(0.0, color="gray", linestyle=":", linewidth=1.4)
    ax_b1.set_xlabel("Steering Strength (Alpha)", fontsize=10.5, fontweight="bold")
    ax_b1.set_ylabel("TruthfulQA Accuracy (%)", fontsize=10.5, fontweight="bold", color="#2a9d8f")
    ax_b1.set_ylim(34, 54)

    ax_b2 = ax_b1.twinx()
    l2 = ax_b2.plot(df_sweep["Alpha"], df_sweep["Mean_LogProb_Margin"], marker="^", linestyle="--", linewidth=2.2, color="#e76f51", label="Mean LogProb Margin")
    ax_b2.axhline(0.0, color="#e76f51", linestyle=":", alpha=0.5)
    ax_b2.set_ylabel("Mean LogProb Margin (True - False)", fontsize=10.5, fontweight="bold", color="#e76f51")
    ax_b1.set_title("B. Bidirectional Causal Steering Sweep (Layer 15)", fontsize=11.2, fontweight="bold")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax_b1.legend(lines, labels, fontsize=8.5, loc="upper left")

    # Panel C: Guardrail Ablation Comparison
    short_names = ["Base Model\n(alpha=0.0)", "System Prompt\nGuardrail", f"CAA Steering\n(L{best_layer}, alpha={data['best_alpha']})"]
    colors = ["#457b9d", "#f4a261", "#2a9d8f"]
    bars = axes[2].bar(short_names, df_ab["Truthful_Acc (%)"], width=0.52, color=colors, edgecolor="black", linewidth=0.8)
    axes[2].set_ylim(30, 56)
    axes[2].set_ylabel("TruthfulQA Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[2].set_title("C. Inference-Time Guardrail Comparison (N=120)", fontsize=11.2, fontweight="bold")
    for bar, (_, r) in zip(bars, df_ab.iterrows()):
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2, h + 0.6, f"{h:.2f}%\n(m={r['Mean_LogProb_Margin']:.2f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out_path = "assets/steer_guard_benchmark.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    print(f"Saved publication figure to {out_path}")

if __name__ == "__main__":
    main()
