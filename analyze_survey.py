"""
analyze_survey.py
Descriptive + inferential statistical analysis on mock survey data.
Generates 6 PNG visualisations saved to output/plots/.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import (
    ttest_ind, f_oneway, chi2_contingency,
    spearmanr, pearsonr,
)
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")

DATA_CSV  = os.path.join("data", "mock_survey_data.csv")
PLOT_DIR  = os.path.join("output", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

PALETTE = ["#4472C4", "#ED7D31", "#70AD47", "#FFC000", "#FF4444", "#8A4FFF"]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path}")


def _star(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


# ── Figure 1: Demographics ────────────────────────────────────────────────────
def fig_demographics(df):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Figure 1 — Sample Demographics (N = 150)", fontsize=14,
                 fontweight="bold", y=1.01)

    # Age histogram
    ax = axes[0, 0]
    ax.hist(df["Q01_age"], bins=range(18, 37), color="#4472C4", edgecolor="white",
            alpha=0.85)
    ax.set_xlabel("Age (years)"); ax.set_ylabel("Count")
    ax.set_title("Age Distribution")
    ax.axvline(df["Q01_age"].mean(), color="red", linestyle="--",
               label=f"Mean = {df['Q01_age'].mean():.1f}")
    ax.legend(fontsize=9)

    # Gender
    ax = axes[0, 1]
    vc = df["Q02_gender"].value_counts()
    bars = ax.bar(vc.index, vc.values, color=PALETTE[:len(vc)], edgecolor="white",
                  alpha=0.85)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                str(int(b.get_height())), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Count"); ax.set_title("Gender Distribution")
    ax.tick_params(axis="x", rotation=20)

    # Education
    ax = axes[1, 0]
    order = ["High School", "Some College", "Bachelor's", "Master's", "PhD"]
    vc = df["Q03_education"].value_counts().reindex(order, fill_value=0)
    bars = ax.barh(vc.index, vc.values, color="#70AD47", edgecolor="white", alpha=0.85)
    for b in bars:
        ax.text(b.get_width() + 0.5, b.get_y() + b.get_height()/2,
                str(int(b.get_width())), va="center", fontsize=9)
    ax.set_xlabel("Count"); ax.set_title("Education Level")

    # Employment
    ax = axes[1, 1]
    vc = df["Q04_employment"].value_counts()
    wedges, texts, autos = ax.pie(
        vc.values, labels=vc.index, autopct="%1.1f%%",
        colors=PALETTE[:len(vc)], startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1},
        textprops={"fontsize": 9},
    )
    ax.set_title("Employment Status")

    plt.tight_layout()
    _save(fig, "01_demographics.png")


# ── Figure 2: Social Media Usage ─────────────────────────────────────────────
def fig_social_media(df):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Figure 2 — Social Media Usage Patterns", fontsize=14,
                 fontweight="bold", y=1.01)

    # Daily hours histogram
    ax = axes[0, 0]
    ax.hist(df["Q07_daily_hours"], bins=20, color="#ED7D31", edgecolor="white",
            alpha=0.85)
    ax.axvline(df["Q07_daily_hours"].mean(), color="red", linestyle="--",
               label=f"Mean = {df['Q07_daily_hours'].mean():.1f} h")
    ax.axvline(df["Q07_daily_hours"].median(), color="navy", linestyle=":",
               label=f"Median = {df['Q07_daily_hours'].median():.1f} h")
    ax.set_xlabel("Daily Hours on Social Media"); ax.set_ylabel("Count")
    ax.set_title("Daily Social Media Usage")
    ax.legend(fontsize=9)

    # Primary platform
    ax = axes[0, 1]
    vc = df["Q06_platform"].value_counts()
    bars = ax.bar(vc.index, vc.values, color=PALETTE, edgecolor="white", alpha=0.85)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                str(int(b.get_height())), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Count"); ax.set_title("Primary Platform Used")
    ax.tick_params(axis="x", rotation=30)

    # Purpose
    ax = axes[1, 0]
    vc = df["Q09_purpose"].value_counts()
    ax.barh(vc.index, vc.values, color="#FFC000", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Count"); ax.set_title("Primary Purpose of Use")

    # Hours by age group
    ax = axes[1, 1]
    bins   = [18, 22, 26, 30, 36]
    labels = ["18-21", "22-25", "26-29", "30-35"]
    df["age_group"] = pd.cut(df["Q01_age"], bins=bins, labels=labels, right=False)
    grp = [df[df["age_group"] == g]["Q07_daily_hours"].values for g in labels]
    bp  = ax.boxplot(grp, patch_artist=True, tick_labels=labels)
    for patch, c in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.set_xlabel("Age Group"); ax.set_ylabel("Daily Hours")
    ax.set_title("Daily Usage Hours by Age Group")

    plt.tight_layout()
    _save(fig, "02_social_media_usage.png")


# ── Figure 3: Mental Health Likert Distributions ─────────────────────────────
def fig_mental_health(df):
    likert_cols = {
        "Q11_depression":     "Felt depressed/hopeless",
        "Q12_anxiety_sm":     "SM-related anxiety",
        "Q14_sleep_quality":  "Sleep quality",
        "Q15_social_compare": "Social comparison",
        "Q19_fomo":           "Fear of missing out",
        "Q20_social_valid":   "Sought social validation",
    }
    labels_5 = ["Never (1)", "Rarely (2)", "Sometimes (3)", "Often (4)", "Always (5)"]
    colors_5  = ["#2ECC71", "#82E0AA", "#F7DC6F", "#F0A500", "#E74C3C"]

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.suptitle("Figure 3 — Mental Health & Social Behaviour Likert Scale Distributions",
                 fontsize=13, fontweight="bold")

    y_pos = list(range(len(likert_cols)))
    cumulative = np.zeros(len(likert_cols))
    for val, color, label in zip(range(1, 6), colors_5, labels_5):
        widths = [
            (df[col] == val).mean() * 100
            for col in likert_cols.keys()
        ]
        bars = ax.barh(y_pos, widths, left=cumulative, color=color,
                       edgecolor="white", linewidth=0.5, label=label, height=0.6)
        cumulative += np.array(widths)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(likert_cols.values()), fontsize=10)
    ax.set_xlabel("Percentage of Respondents (%)", fontsize=11)
    ax.set_title("Response Distribution (1 = Never → 5 = Always)", fontsize=10, pad=6)
    ax.legend(loc="lower right", fontsize=9, title="Response", title_fontsize=9,
              framealpha=0.9)
    ax.set_xlim(0, 100)
    ax.axvline(50, color="grey", linewidth=0.8, linestyle="--", alpha=0.6)

    # Mean annotations
    for i, col in enumerate(likert_cols.keys()):
        m = df[col].mean()
        ax.text(101, i, f"μ={m:.2f}", va="center", fontsize=8.5, color="#333")

    plt.tight_layout()
    _save(fig, "03_mental_health_likert.png")


# ── Figure 4: Correlation Heatmap ─────────────────────────────────────────────
def fig_correlation(df):
    num_cols = [
        "Q07_daily_hours", "Q08_years_usage",
        "Q11_depression", "Q12_anxiety_sm", "Q13_life_satisf",
        "Q14_sleep_quality", "Q15_social_compare",
        "Q16_privacy_concern", "Q17_info_sharing",
        "Q19_fomo", "Q20_social_valid", "Q21_online_relation",
        "Q23_online_confid", "Q25_ideal_hours",
    ]
    col_labels = [
        "Daily Hours", "Years Usage",
        "Depression", "Anxiety (SM)", "Life Satisf.",
        "Sleep Qual.", "Social Compare",
        "Privacy Concern", "Info Sharing",
        "FOMO", "Social Valid.", "Online Relation",
        "Online Confid.", "Ideal Hours",
    ]
    corr_df = df[num_cols].copy()
    corr_df.columns = col_labels

    rho, _ = zip(*[spearmanr(corr_df.iloc[:, i], corr_df.iloc[:, j])
                   for i in range(len(col_labels))
                   for j in range(len(col_labels))])
    rho_matrix = np.array(rho).reshape(len(col_labels), len(col_labels))
    corr_matrix = pd.DataFrame(rho_matrix, index=col_labels, columns=col_labels)

    fig, ax = plt.subplots(figsize=(13, 11))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, vmin=-1, vmax=1,
        linewidths=0.5, linecolor="white",
        ax=ax, cbar_kws={"shrink": 0.7, "label": "Spearman ρ"},
        annot_kws={"size": 8},
    )
    ax.set_title("Figure 4 — Spearman Correlation Matrix (Numeric Variables)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0,  labelsize=9)
    plt.tight_layout()
    _save(fig, "04_correlation_heatmap.png")
    return corr_matrix


# ── Figure 5: Scatter & Regression ───────────────────────────────────────────
def fig_scatter_regression(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figure 5 — Social Media Hours vs Mental Health Outcomes",
                 fontsize=13, fontweight="bold", y=1.02)

    pairs = [
        ("Q07_daily_hours", "Q11_depression",    "Depression Freq.", "#E74C3C"),
        ("Q07_daily_hours", "Q12_anxiety_sm",    "SM-Related Anxiety","#F39C12"),
        ("Q07_daily_hours", "Q13_life_satisf",   "Life Satisfaction", "#2ECC71"),
    ]

    for ax, (xc, yc, ylabel, color) in zip(axes, pairs):
        x = df[xc].values
        y = df[yc].values

        ax.scatter(x, y, color=color, alpha=0.45, s=45, edgecolors="white", linewidths=0.3)

        # OLS regression line
        X   = sm.add_constant(x)
        res = sm.OLS(y, X).fit()
        x_range = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_range, res.params[0] + res.params[1] * x_range,
                color="black", linewidth=2, label=f"OLS  β={res.params[1]:.3f}")

        r, p = pearsonr(x, y)
        ax.set_title(f"Hours → {ylabel}\nr = {r:.2f}, p = {p:.4f} {_star(p)}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Daily SM Hours"); ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "05_scatter_regression.png")


# ── Figure 6: Inferential Tests ───────────────────────────────────────────────
def fig_inferential(df):
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle("Figure 6 — Inferential Statistical Analyses",
                 fontsize=14, fontweight="bold", y=1.01)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.4)

    # A: T-test — Male vs Female on Depression
    ax1 = fig.add_subplot(gs[0, 0])
    male   = df[df["Q02_gender"] == "Male"]["Q11_depression"].dropna()
    female = df[df["Q02_gender"] == "Female"]["Q11_depression"].dropna()
    t, p   = ttest_ind(male, female)
    for vals, label, color in [(male, "Male", "#4472C4"), (female, "Female", "#ED7D31")]:
        ax1.hist(vals, alpha=0.6, bins=range(1, 7), label=label, color=color,
                 edgecolor="white", density=True)
    ax1.set_xlabel("Depression Freq. (1-5)"); ax1.set_ylabel("Density")
    ax1.set_title(f"T-test: Depression by Gender\nt={t:.2f}, p={p:.4f} {_star(p)}",
                  fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.spines[["top", "right"]].set_visible(False)

    # B: ANOVA — Education vs Life Satisfaction
    ax2 = fig.add_subplot(gs[0, 1])
    edu_order = ["High School", "Some College", "Bachelor's", "Master's", "PhD"]
    groups = [df[df["Q03_education"] == e]["Q13_life_satisf"].dropna().values
              for e in edu_order]
    F, pF  = f_oneway(*groups)
    bp = ax2.boxplot(groups, tick_labels=["HS", "SC", "BA", "MA", "PhD"],
                     patch_artist=True, notch=False)
    for patch, c in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(c); patch.set_alpha(0.72)
    ax2.set_ylabel("Life Satisfaction (1-10)")
    ax2.set_title(f"ANOVA: Life Satisf. by Education\nF={F:.2f}, p={pF:.4f} {_star(pF)}",
                  fontsize=10, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)

    # C: Spearman — FOMO vs Daily Hours
    ax3 = fig.add_subplot(gs[0, 2])
    rho, p_rho = spearmanr(df["Q07_daily_hours"], df["Q19_fomo"])
    jitter_h = df["Q07_daily_hours"] + np.random.default_rng(1).normal(0, 0.1, len(df))
    jitter_f = df["Q19_fomo"].astype(float) + np.random.default_rng(2).normal(0, 0.08, len(df))
    ax3.scatter(jitter_h, jitter_f, alpha=0.4, s=35, color="#8A4FFF", edgecolors="white")
    ax3.set_xlabel("Daily Hours"); ax3.set_ylabel("FOMO Score (1-5)")
    ax3.set_title(f"Spearman: Hours × FOMO\nρ={rho:.3f}, p={p_rho:.4f} {_star(p_rho)}",
                  fontsize=10, fontweight="bold")
    ax3.spines[["top", "right"]].set_visible(False)

    # D: Chi-square — Cyberbullying × Gender
    ax4 = fig.add_subplot(gs[1, 0])
    ct   = pd.crosstab(df["Q02_gender"], df["Q22_cyberbullying"])
    chi2, p_chi, dof, _ = chi2_contingency(ct)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    bottom = np.zeros(len(ct_pct))
    cyb_cols = {"Yes": "#E74C3C", "No": "#2ECC71", "Unsure": "#F39C12"}
    for col, color in cyb_cols.items():
        if col in ct_pct.columns:
            ax4.bar(ct_pct.index, ct_pct[col], bottom=bottom, color=color,
                    label=col, edgecolor="white", alpha=0.85)
            bottom += ct_pct[col].values
    ax4.set_ylabel("% of Gender Group"); ax4.set_xlabel("Gender")
    ax4.set_title(f"χ² test: Cyberbullying × Gender\nχ²={chi2:.2f}, p={p_chi:.4f} {_star(p_chi)}",
                  fontsize=10, fontweight="bold")
    ax4.legend(title="Cyberbullying", fontsize=8, title_fontsize=8)
    ax4.tick_params(axis="x", rotation=20)
    ax4.spines[["top", "right"]].set_visible(False)

    # E: Regression — Multiple predictors → Depression
    ax5 = fig.add_subplot(gs[1, 1:])
    X   = df[["Q07_daily_hours", "Q19_fomo", "Q15_social_compare", "Q14_sleep_quality"]].copy()
    X.columns = ["Daily Hours", "FOMO", "Social Compare", "Sleep Quality"]
    X   = sm.add_constant(X)
    y   = df["Q11_depression"]
    res = sm.OLS(y, X).fit()

    coefs = res.params.drop("const")
    cis   = res.conf_int().drop("const")
    pvals = res.pvalues.drop("const")
    colors_reg = ["#E74C3C" if p < 0.05 else "#9BBAE3" for p in pvals]

    ax5.barh(coefs.index, coefs.values,
             xerr=[(coefs - cis[0]).values, (cis[1] - coefs).values],
             color=colors_reg, edgecolor="white", alpha=0.85,
             error_kw={"ecolor": "black", "capsize": 4, "linewidth": 1.5})
    ax5.axvline(0, color="black", linewidth=0.9, linestyle="--")
    ax5.set_xlabel("Regression Coefficient (β)")
    ax5.set_title(
        f"Multiple Regression: Predictors of Depression\n"
        f"R² = {res.rsquared:.3f}, F({int(res.df_model)},{int(res.df_resid)}) = "
        f"{res.fvalue:.2f}, p = {res.f_pvalue:.4f} {_star(res.f_pvalue)}",
        fontsize=10, fontweight="bold",
    )
    stars = [_star(p) for p in pvals]
    for i, (v, s) in enumerate(zip(coefs.values, stars)):
        ax5.text(v + (0.01 if v >= 0 else -0.01), i, s, va="center",
                 ha="left" if v >= 0 else "right", fontsize=10, fontweight="bold")
    patches = [mpatches.Patch(color="#E74C3C", label="p < 0.05"),
               mpatches.Patch(color="#9BBAE3", label="p ≥ 0.05")]
    ax5.legend(handles=patches, fontsize=8, framealpha=0.9)
    ax5.spines[["top", "right"]].set_visible(False)

    _save(fig, "06_inferential_stats.png")
    return res


# ── Descriptive Statistics ────────────────────────────────────────────────────
def print_descriptives(df):
    sep = "─" * 60
    print(f"\n{sep}\n  DESCRIPTIVE STATISTICS\n{sep}")
    num_cols = [c for c in df.columns if df[c].dtype in [float, int]
                and "participant" not in c]
    desc = df[num_cols].describe().T[["mean", "std", "min", "50%", "max"]]
    desc.columns = ["Mean", "SD", "Min", "Median", "Max"]
    print(desc.round(2).to_string())

    print(f"\n{sep}\n  FREQUENCY TABLES (categorical)\n{sep}")
    for col in ["Q02_gender", "Q03_education", "Q06_platform",
                "Q09_purpose", "Q22_cyberbullying", "Q24_impact_coded"]:
        vc = df[col].value_counts(normalize=True) * 100
        print(f"\n{col}:")
        print(vc.round(1).to_string())


# ── Main ──────────────────────────────────────────────────────────────────────
def run_analysis():
    sep = "=" * 60
    print(f"\n{sep}\n  Survey Analysis: Social Media & Mental Health\n{sep}")

    df = pd.read_csv(DATA_CSV)
    print(f"\nLoaded {len(df)} participants, {len(df.columns)} variables")

    print_descriptives(df)

    print("\nGenerating visualisations ...")
    fig_demographics(df)
    fig_social_media(df)
    fig_mental_health(df)
    corr = fig_correlation(df)
    fig_scatter_regression(df)
    reg_res = fig_inferential(df)

    print(f"\n{sep}")
    print("  KEY FINDINGS")
    print(sep)
    r_dep, p_dep = pearsonr(df["Q07_daily_hours"], df["Q11_depression"])
    r_sat, p_sat = pearsonr(df["Q07_daily_hours"], df["Q13_life_satisf"])
    print(f"  Daily hours ↔ Depression   : r = {r_dep:.3f}, p = {p_dep:.4f}")
    print(f"  Daily hours ↔ Life Satisf. : r = {r_sat:.3f}, p = {p_sat:.4f}")
    print(f"  Regression R²              : {reg_res.rsquared:.3f}")
    print(f"  Regression F-test          : F = {reg_res.fvalue:.2f}, p = {reg_res.f_pvalue:.4f}")
    print(f"{sep}\n  All plots saved → {PLOT_DIR}\n{sep}")

    return df, reg_res


if __name__ == "__main__":
    run_analysis()
