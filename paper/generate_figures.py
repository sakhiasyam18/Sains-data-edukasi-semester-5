"""Generate 300-DPI publication-ready PNG figures for the academic paper."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

from pipeline.clustering import evaluate_clustering_range
from pipeline.data_manager import discover_datasets, load_entry_dataframe
from pipeline.eda import compute_hypothesis_tests
from pipeline.modeling import CLASSIFICATION_ALGOS, train_and_evaluate_suite
from pipeline.preprocessing import prepare_data_bundle

FIGURES_DIR = ROOT_DIR / "paper" / "figures"


def _configure_academic_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _configure_academic_plot_style()

    entries = {e.dataset_id: e for e in discover_datasets()}
    sp_entry = next(e for e in entries.values() if e.path and e.path.name == "StudentsPerformance.csv")
    df = load_entry_dataframe(sp_entry)

    # --- FIGURE 1: Score Distributions & Pass Threshold ---
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = {"math score": "#1D4ED8", "reading score": "#0D9488", "writing score": "#D97706"}
    labels = {"math score": "Nilai Matematika (Math)", "reading score": "Nilai Membaca (Reading)", "writing score": "Nilai Menulis (Writing)"}
    for col in ("math score", "reading score", "writing score"):
        sns.kdeplot(df[col], ax=ax, label=labels[col], color=colors[col], linewidth=2.0, fill=True, alpha=0.12)
    ax.axvline(60, color="#DC2626", linestyle="--", linewidth=1.6, label="Ambang Kelulusan (60 Poin)")
    ax.set_title("Distribusi Kepadatan Skor Ujian Siswa (N = 1.000)")
    ax.set_xlabel("Nilai Ujian (Skala 0-100 Poin)")
    ax.set_ylabel("Densitas Probabilitas")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_distribusi_skor.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 2: Socio-Economic & Prep Course Impact on Math Pass Rate ---
    bundle_a = prepare_data_bundle(
        df_source=df,
        dataset_key=sp_entry.dataset_id,
        dataset_name=sp_entry.name,
        target_col="math score",
        task_type="Binary Classification",
        threshold_val=60.0,
        positive_class=None,
        missing_strategy="Imputasi Median (Numerik) & Modus (Kategorikal)",
        remove_duplicates=True,
        drop_cols=["reading score", "writing score"],
        encoding_method="One-Hot Encoding",
    )
    _, cat_t = compute_hypothesis_tests(
        bundle_a.raw_cleaned_df, bundle_a.y, "math score", bundle_a.numeric_features, bundle_a.categorical_features
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.4))
    df_plot = df.copy()
    df_plot["Lulus Math"] = (df_plot["math score"] >= 60).astype(int) * 100.0

    lunch_rates = df_plot.groupby("lunch")["Lulus Math"].mean().reindex(["standard", "free/reduced"])
    bars1 = ax1.bar(["Standard\n(n=645)", "Free/Reduced\n(n=355)"], lunch_rates.values, color=["#1D4ED8", "#94A3B8"], width=0.55)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Tingkat Kelulusan Matematika (%)")
    ax1.set_title("Pengaruh Status Makan Siang\n(Chi-Square p < 0,001; V = 0,267)")
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontweight="bold", fontsize=8.5)

    prep_rates = df_plot.groupby("test preparation course")["Lulus Math"].mean().reindex(["completed", "none"])
    bars2 = ax2.bar(["Completed\n(n=358)", "None\n(n=642)"], prep_rates.values, color=["#0D9488", "#94A3B8"], width=0.55)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Tingkat Kelulusan Matematika (%)")
    ax2.set_title("Pengaruh Kursus Persiapan\n(Chi-Square p < 0,001; V = 0,126)")
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.1f}%", ha="center", fontweight="bold", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_chi_square_korelasi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 3: K-Means Elbow & Silhouette Evaluation ---
    X_clust = StandardScaler().fit_transform(bundle_a.cluster_ready_df.to_numpy(dtype=float))
    eval_df, best_k = evaluate_clustering_range(X_clust, k_min=2, k_max=6, algorithm="K-Means")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.4))
    ax1.plot(eval_df["K"], eval_df["WCSS (Inertia)"], marker="o", color="#1D4ED8", linewidth=2.0)
    ax1.set_title("Elbow Method (WCSS)")
    ax1.set_xlabel("Jumlah Cluster (K)")
    ax1.set_ylabel("Within-Cluster Sum of Squares")
    ax1.set_xticks(eval_df["K"])

    ax2.plot(eval_df["K"], eval_df["Silhouette Score"], marker="s", color="#0D9488", linewidth=2.0)
    ax2.axvline(best_k, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Optimal K = {best_k}")
    ax2.set_title("Validasi Silhouette Score")
    ax2.set_xlabel("Jumlah Cluster (K)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(eval_df["K"])
    ax2.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_clustering_kmeans.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 4: ROC Curve Comparison (Scenario A Pre-Exam vs Scenario B Leakage) ---
    res_a = train_and_evaluate_suite(
        prepared=bundle_a,
        algo_choices=CLASSIFICATION_ALGOS,
        test_size=0.2,
        cv_folds=5,
        scaler_choice="StandardScaler",
        do_hyperparameter=False,
        balanced_weights=False,
    )
    bundle_b = prepare_data_bundle(
        df_source=df,
        dataset_key=sp_entry.dataset_id,
        dataset_name=sp_entry.name,
        target_col="math score",
        task_type="Binary Classification",
        threshold_val=60.0,
        positive_class=None,
        missing_strategy="Imputasi Median (Numerik) & Modus (Kategorikal)",
        remove_duplicates=True,
        drop_cols=[],
        encoding_method="One-Hot Encoding",
    )
    res_b = train_and_evaluate_suite(
        prepared=bundle_b,
        algo_choices=["Gradient Boosting", "Logistic Regression"],
        test_size=0.2,
        cv_folds=5,
        scaler_choice="StandardScaler",
        do_hyperparameter=False,
        balanced_weights=False,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6))
    pal_a = ["#1D4ED8", "#0D9488", "#D97706", "#7C3AED", "#0284C7"]
    for idx, m_name in enumerate(["Gradient Boosting", "MLP Neural Net", "Logistic Regression", "K-Nearest Neighbors", "Gaussian Naive Bayes"]):
        det = res_a["models_detail"][m_name]
        fpr, tpr, _ = roc_curve(res_a["y_test"], det["y_prob"])
        ax1.plot(fpr, tpr, color=pal_a[idx], linewidth=1.8, label=f"{m_name} (AUC={det['metrics']['ROC-AUC']:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
    ax1.set_title("Skenario A: Pre-Exam (Bebas Leakage)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")

    pal_b = ["#DC2626", "#9333EA"]
    for idx, m_name in enumerate(["Gradient Boosting", "Logistic Regression"]):
        det = res_b["models_detail"][m_name]
        fpr, tpr, _ = roc_curve(res_b["y_test"], det["y_prob"])
        ax2.plot(fpr, tpr, color=pal_b[idx], linewidth=2.0, label=f"{m_name} (AUC={det['metrics']['ROC-AUC']:.3f})")
    ax2.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
    ax2.set_title("Skenario B: Audit Leakage (Dengan Reading/Writing)")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_roc_perbandingan_model.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 5: Permutation Importance & Top Logistic Regression Odds Ratios ---
    perm = res_a["perm_importance"].sort_values("Importance Mean", ascending=True)
    lr_coef = res_a["lr_coefficients"].head(8).sort_values("Koefisien (Log-Odds)", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.6))
    ax1.barh(perm["Fitur"], perm["Importance Mean"], xerr=perm["Importance SD"], color="#1D4ED8", capsize=3, height=0.55)
    ax1.set_title(f"Permutation Importance ({res_a['best_model_name']})")
    ax1.set_xlabel("Penurunan Rata-rata Macro F1")

    bar_colors = ["#0D9488" if v >= 0 else "#DC2626" for v in lr_coef["Koefisien (Log-Odds)"]]
    ax2.barh(lr_coef["Fitur Ter-encode"], lr_coef["Koefisien (Log-Odds)"], color=bar_colors, height=0.6)
    ax2.axvline(0, color="#0F172A", linewidth=0.9)
    ax2.set_title("Arah Pengaruh Fitur (Log-Odds LR)")
    ax2.set_xlabel("Koefisien Log-Odds")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_feature_importance_leakage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Generated 5 figures at 300 DPI in:", FIGURES_DIR)


if __name__ == "__main__":
    main()
