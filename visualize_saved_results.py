import numpy as np
import matplotlib.pyplot as plt


def load_results(path="data/hyperparameter_search_results.npy"):
    """Load saved hyperparameter search results."""
    data = np.load(path, allow_pickle=True).item()
    return data["results"]["params"], np.array(data["results"]["f1_score"])


def main():
    params, f1_scores = load_results(
        path="plots/parameter_combinations_oversampled.png"
    )

    # Identify best configuration
    best_idx = np.argmax(f1_scores)
    best_params = params[best_idx]

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(f1_scores))
    ax.plot(x, f1_scores, "b-", linewidth=1.2, alpha=0.6)
    scatter = ax.scatter(x, f1_scores, c=f1_scores, cmap="viridis", s=50, picker=True)

    ax.scatter(
        best_idx,
        f1_scores[best_idx],
        c="red",
        s=120,
        zorder=5,
        label=f"Best F1={f1_scores[best_idx]:.4f}",
        edgecolor="black",
    )

    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Parameter combination index", fontsize=12)
    ax.set_ylabel("F1 score", fontsize=12)
    ax.set_title(
        "Hyperparameter search results (click points to inspect parameters)",
        fontsize=14,
    )

    # Text box for best configuration
    best_txt = "\n".join(
        [
            "Best configuration:",
            f"  λ = {best_params['lambda_']:.1e}",
            f"  γ = {best_params['gamma']:.2f}",
            f"  threshold = {best_params['sigmoid_threshold']}",
            f"  missing_threshold = {best_params['missing_threshold']}",
            f"  regularization = {best_params['regularization']}",
        ]
    )
    ax.text(
        0.02,
        0.02,
        best_txt,
        transform=ax.transAxes,
        fontsize=11,
        bbox=dict(facecolor="white", alpha=0.85),
        verticalalignment="bottom",
    )

    # Annotation box for interactive display
    annot = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(20, 20),
        textcoords="offset points",
        bbox=dict(boxstyle="round", fc="w"),
        arrowprops=dict(arrowstyle="->"),
    )
    annot.set_visible(False)

    def format_param_text(idx):
        conf = params[idx]
        lines = [
            f"Index: {idx}",
            f"F1: {f1_scores[idx]:.4f}",
            f"λ: {conf['lambda_']:.1e}",
            f"γ: {conf['gamma']:.2f}",
            f"threshold: {conf['sigmoid_threshold']}",
            f"missing_thres: {conf['missing_threshold']}",
            f"regularization: {conf['regularization']}",
        ]
        return "\n".join(lines)

    def on_pick(event):
        ind = event.ind[0]
        annot.xy = (x[ind], f1_scores[ind])
        annot.set_text(format_param_text(ind))
        annot.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
