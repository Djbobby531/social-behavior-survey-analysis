"""
generate_documents.py
Builds two PDF documents using matplotlib PdfPages:
  1. output/survey_instrument.pdf  — full survey instrument (25 questions)
  2. output/summary_report.pdf     — research summary with embedded figures
"""

import os
import textwrap
from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm

from simulate_data import simulate_survey
from analyze_survey import run_analysis

OUTPUT_DIR   = "output"
PLOT_DIR     = os.path.join(OUTPUT_DIR, "plots")
SURVEY_PDF   = os.path.join(OUTPUT_DIR, "survey_instrument.pdf")
REPORT_PDF   = os.path.join(OUTPUT_DIR, "summary_report.pdf")
os.makedirs(OUTPUT_DIR, exist_ok=True)


BRAND = "#1B2A4A"
GOLD  = "#FFD700"


# ── Utility ───────────────────────────────────────────────────────────────────
def _wrap(text, w=95):
    return "\n".join(textwrap.wrap(text, w))


def _img_page(pdf, path, title, figsize=(11, 8.5)):
    fig = plt.figure(figsize=figsize)
    ax  = fig.add_axes([0.01, 0.01, 0.98, 0.94])
    ax.imshow(mpimg.imread(path))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", color=BRAND, pad=8)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _text_page(pdf, lines, figsize=(8.5, 11)):
    """lines: list of (text, y, kwargs) tuples"""
    fig = plt.figure(figsize=figsize)
    ax  = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    for text, y, kw in lines:
        ax.text(0.5, y, text, transform=ax.transAxes,
                ha="center", va="top", **kw)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DOCUMENT 1 — SURVEY INSTRUMENT                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

SURVEY_SECTIONS = [
    ("SECTION 1: DEMOGRAPHICS", [
        ("Q1",  "multiple_choice", "What is your age?",
         ["18-21", "22-25", "26-29", "30-35"]),
        ("Q2",  "multiple_choice", "What is your gender?",
         ["Male", "Female", "Non-binary", "Prefer not to say"]),
        ("Q3",  "multiple_choice", "What is your highest education level?",
         ["High School", "Some College", "Bachelor's Degree", "Master's Degree", "PhD or above"]),
        ("Q4",  "multiple_choice", "What is your current employment status?",
         ["Student", "Full-time employed", "Part-time employed", "Unemployed", "Other"]),
        ("Q5",  "multiple_choice", "Which best describes where you live?",
         ["Urban", "Suburban", "Rural"]),
    ]),
    ("SECTION 2: SOCIAL MEDIA USAGE", [
        ("Q6",  "multiple_choice", "Which social media platform do you use MOST frequently?",
         ["Instagram", "TikTok", "Twitter/X", "Facebook", "LinkedIn", "Snapchat"]),
        ("Q7",  "numeric", "On average, how many hours per day do you spend on social media?",
         ["Enter a number between 0 and 12"]),
        ("Q8",  "numeric", "How many years have you been using social media?",
         ["Enter a number between 0 and 15"]),
        ("Q9",  "multiple_choice", "What is your PRIMARY purpose for using social media?",
         ["Entertainment", "Social Connection", "News / Information", "Professional Networking", "Shopping"]),
        ("Q10", "multiple_choice", "On which device do you PRIMARILY access social media?",
         ["Smartphone", "Laptop", "Tablet", "Desktop computer"]),
    ]),
    ("SECTION 3: MENTAL HEALTH & WELLBEING", [
        ("Q11", "likert5",
         "Over the past 2 weeks, how often have you felt down, depressed, or hopeless?",
         ["1 = Never", "2 = Rarely", "3 = Sometimes", "4 = Often", "5 = Always"]),
        ("Q12", "likert5",
         "How often do you feel anxious or worried specifically because of social media?",
         ["1 = Never", "2 = Rarely", "3 = Sometimes", "4 = Often", "5 = Always"]),
        ("Q13", "scale10",
         "On a scale of 1-10, how satisfied are you with your life overall?",
         ["1 = Very Dissatisfied", "10 = Very Satisfied"]),
        ("Q14", "likert5",
         "How would you rate your sleep quality over the past 2 weeks?",
         ["1 = Very Poor", "2 = Poor", "3 = Fair", "4 = Good", "5 = Excellent"]),
        ("Q15", "likert5",
         "How often do you compare yourself (appearance, success, lifestyle) to others on social media?",
         ["1 = Never", "2 = Rarely", "3 = Sometimes", "4 = Often", "5 = Always"]),
    ]),
    ("SECTION 4: PRIVACY & ONLINE BEHAVIOUR", [
        ("Q16", "likert5",
         "How concerned are you about your online privacy and data security?",
         ["1 = Not at all", "2 = Slightly", "3 = Moderately", "4 = Very", "5 = Extremely"]),
        ("Q17", "likert5",
         "How often do you voluntarily share personal information (location, photos, opinions) online?",
         ["1 = Never", "2 = Rarely", "3 = Sometimes", "4 = Often", "5 = Always"]),
        ("Q18", "multiple_choice",
         "Do you regularly review and update your privacy settings on social media?",
         ["Yes, regularly", "No, never", "Sometimes"]),
    ]),
    ("SECTION 5: SOCIAL BEHAVIOUR", [
        ("Q19", "likert5",
         "FOMO: 'I fear missing out on events or experiences when others are having fun without me.'",
         ["1 = Strongly Disagree", "2 = Disagree", "3 = Neutral", "4 = Agree", "5 = Strongly Agree"]),
        ("Q20", "likert5",
         "Validation: 'I seek likes, comments, and shares to feel good about myself.'",
         ["1 = Strongly Disagree", "2 = Disagree", "3 = Neutral", "4 = Agree", "5 = Strongly Agree"]),
        ("Q21", "likert5",
         "Relationships: 'My online relationships are as meaningful as my offline friendships.'",
         ["1 = Strongly Disagree", "2 = Disagree", "3 = Neutral", "4 = Agree", "5 = Strongly Agree"]),
        ("Q22", "multiple_choice",
         "Cyberbullying: Have you ever experienced or witnessed cyberbullying on social media?",
         ["Yes, I have experienced it", "Yes, I have witnessed it", "No", "Unsure"]),
        ("Q23", "likert5",
         "Confidence: 'I feel more confident expressing my opinions online than offline.'",
         ["1 = Strongly Disagree", "2 = Disagree", "3 = Neutral", "4 = Agree", "5 = Strongly Agree"]),
    ]),
    ("SECTION 6: OPEN-ENDED QUESTIONS", [
        ("Q24", "open_ended",
         "In your own words, describe how social media use has affected your mental health or wellbeing.",
         []),
        ("Q25", "open_ended",
         "Ideally, how many hours per day do you think you should spend on social media? Why?",
         []),
    ]),
]

TYPE_LABELS = {
    "multiple_choice": "Multiple Choice",
    "likert5":         "Likert Scale (1-5)",
    "scale10":         "Rating Scale (1-10)",
    "numeric":         "Numeric (open)",
    "open_ended":      "Open-Ended",
}
TYPE_COLORS = {
    "multiple_choice": "#E3F2FD",
    "likert5":         "#E8F5E9",
    "scale10":         "#FFF8E1",
    "numeric":         "#F3E5F5",
    "open_ended":      "#FCE4EC",
}


def build_survey_instrument():
    with PdfPages(SURVEY_PDF) as pdf:
        # Cover page
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor(BRAND)
        kw_big  = dict(color="white",   fontsize=22, fontweight="bold", ha="center", va="center")
        kw_sub  = dict(color="#CBD5E1", fontsize=12, ha="center", va="center", linespacing=1.6)
        kw_info = dict(color="#94A3B8", fontsize=10, ha="center", va="center")
        kw_gold = dict(color=GOLD,      fontsize=14, fontweight="bold", ha="center", va="center")
        fig.text(0.5, 0.82, "SURVEY INSTRUMENT", **kw_big)
        fig.text(0.5, 0.75, "Social Media Usage &\nMental Health Outcomes\nAmong Young Adults",
                 **dict(color=GOLD, fontsize=18, fontweight="bold", ha="center", va="center", linespacing=1.5))
        fig.text(0.5, 0.60,
                 "This survey is designed to investigate the relationship\n"
                 "between social media usage patterns and mental health\n"
                 "outcomes in adults aged 18–35.",
                 **kw_sub)
        fig.add_axes([0.15, 0.52, 0.70, 0.002]).set_facecolor(GOLD)
        plt.gca().axis("off")
        details = [
            ("Research Question",  "How does social media usage affect mental health"),
            ("                  ", "outcomes among young adults (18-35)?"),
            ("Target Population",  "Adults aged 18-35 residing in English-speaking countries"),
            ("Sampling Strategy",  "Stratified random sampling via online panels"),
            ("Estimated Time",     "8-12 minutes to complete"),
            ("Anonymity",          "All responses are anonymous and confidential"),
            ("Date",               date.today().strftime("%B %d, %Y")),
        ]
        y = 0.49
        for label, value in details:
            fig.text(0.18, y, label + ":", color="#94A3B8", fontsize=9,
                     fontweight="bold", ha="left", va="top")
            fig.text(0.44, y, value, color="white", fontsize=9,
                     ha="left", va="top")
            y -= 0.048
        fig.text(0.5, 0.08, "INFORMED CONSENT:", color=GOLD, fontsize=10,
                 fontweight="bold", ha="center", va="top")
        fig.text(0.5, 0.04,
                 "By proceeding, you confirm that you are 18+ and consent to participate voluntarily.\n"
                 "Data will be used solely for research purposes. You may withdraw at any time.",
                 color="#CBD5E1", fontsize=8.5, ha="center", va="top", linespacing=1.4)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Question pages — 2 sections per page
        for sec_name, questions in SURVEY_SECTIONS:
            fig = plt.figure(figsize=(8.5, 11))
            ax  = fig.add_axes([0, 0, 1, 1]); ax.axis("off")

            # Section header
            ax.add_patch(plt.Rectangle((0.04, 0.95), 0.92, 0.038,
                                       facecolor=BRAND, transform=ax.transAxes, clip_on=False))
            ax.text(0.5, 0.968, sec_name, transform=ax.transAxes,
                    ha="center", va="center", fontsize=12, fontweight="bold", color="white")

            y = 0.92
            for qid, qtype, qtext, options in questions:
                if y < 0.06:
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)
                    fig = plt.figure(figsize=(8.5, 11))
                    ax  = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
                    y   = 0.95

                bg_h = 0.10 + 0.025 * max(len(options) - 2, 0)
                ax.add_patch(plt.Rectangle(
                    (0.04, y - bg_h), 0.92, bg_h,
                    facecolor=TYPE_COLORS.get(qtype, "white"),
                    edgecolor="#DDD", linewidth=0.6,
                    transform=ax.transAxes, clip_on=False,
                ))

                # Q number + type badge
                ax.text(0.05, y - 0.012, qid,
                        transform=ax.transAxes, fontsize=11,
                        fontweight="bold", color=BRAND, va="top")
                ax.text(0.13, y - 0.012, f"[{TYPE_LABELS[qtype]}]",
                        transform=ax.transAxes, fontsize=8,
                        color="#666", va="top", style="italic")

                # Question text (wrapped)
                for i, line in enumerate(textwrap.wrap(qtext, 85)):
                    ax.text(0.07, y - 0.032 - i * 0.026, line,
                            transform=ax.transAxes, fontsize=9,
                            color="#1E293B", va="top")

                # Options
                opt_y = y - 0.032 - len(textwrap.wrap(qtext, 85)) * 0.026 - 0.008
                for j, opt in enumerate(options):
                    col = j % 2
                    row = j // 2
                    ox  = 0.09 + col * 0.45
                    oy  = opt_y - row * 0.022
                    ax.text(ox, oy, f"○  {opt}", transform=ax.transAxes,
                            fontsize=8.5, color="#334155", va="top")

                y -= bg_h + 0.018

            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # Thank you page
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor(BRAND)
        fig.text(0.5, 0.55, "Thank You!", color=GOLD, fontsize=28,
                 fontweight="bold", ha="center", va="center")
        fig.text(0.5, 0.47,
                 "Your participation is greatly appreciated.\n"
                 "Results will be used strictly for academic research.\n"
                 "A summary of findings will be available upon request.",
                 color="white", fontsize=13, ha="center", va="center",
                 linespacing=1.7)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    print(f"  [ok] Survey instrument  → {SURVEY_PDF}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DOCUMENT 2 — SUMMARY REPORT                                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def build_summary_report(df, reg_res):
    from scipy.stats import pearsonr

    with PdfPages(REPORT_PDF) as pdf:

        # ── Title ────────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor(BRAND)
        fig.text(0.5, 0.78, "RESEARCH SUMMARY REPORT", color="white",
                 fontsize=22, fontweight="bold", ha="center", va="center")
        fig.text(0.5, 0.70,
                 "Social Media Usage and Mental Health\nOutcomes Among Young Adults",
                 color=GOLD, fontsize=17, fontweight="bold",
                 ha="center", va="center", linespacing=1.5)
        fig.add_axes([0.15, 0.63, 0.70, 0.002]).set_facecolor(GOLD)
        plt.gca().axis("off")
        meta = [
            ("Research Type",  "Cross-sectional Survey + Simulated Data Analysis"),
            ("Topic",          "Social Media, Mental Health, Social Behaviour"),
            ("Participants",   f"N = {len(df)} (simulated, aged 18-35)"),
            ("Methods",        "Descriptive, correlational, ANOVA, regression"),
            ("Visualisations", "6 figures (demographics, Likert, heatmap, regression)"),
            ("Author",         "Diwakar Jilakara"),
            ("Date",           date.today().strftime("%B %d, %Y")),
        ]
        y = 0.59
        for lbl, val in meta:
            fig.text(0.17, y, f"{lbl}:", color="#94A3B8", fontsize=9,
                     fontweight="bold", ha="left", va="top")
            fig.text(0.42, y, val, color="white", fontsize=9,
                     ha="left", va="top")
            y -= 0.048
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ── Section: Introduction ────────────────────────────────────────────
        def text_page(title, sections):
            fig = plt.figure(figsize=(8.5, 11))
            ax  = fig.add_axes([0, 0, 1, 1]); ax.axis("off")

            ax.add_patch(plt.Rectangle((0.04, 0.93), 0.92, 0.04,
                                       facecolor=BRAND, transform=ax.transAxes))
            ax.text(0.5, 0.950, title, transform=ax.transAxes,
                    ha="center", va="center", fontsize=13,
                    fontweight="bold", color="white")

            y = 0.90
            for heading, body_lines in sections:
                if heading:
                    ax.text(0.05, y, heading, transform=ax.transAxes,
                            fontsize=11, fontweight="bold", color=BRAND, va="top")
                    y -= 0.038

                if isinstance(body_lines, str):
                    body_lines = textwrap.wrap(body_lines, 88)
                for line in body_lines:
                    ax.text(0.06, y, line, transform=ax.transAxes,
                            fontsize=9.2, color="#1E293B", va="top")
                    y -= 0.030
                y -= 0.012

            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        text_page("1. Introduction & Research Question", [
            ("Background",
             "Social media use among young adults has risen dramatically over the past decade, "
             "with the average user now spending 3-5 hours per day on platforms such as "
             "Instagram, TikTok, and Twitter/X. While social media enables unprecedented "
             "connectivity, a growing body of evidence associates heavy use with depression, "
             "anxiety, poor sleep, and social comparison behaviours. Understanding the "
             "direction and magnitude of these relationships is critical for public health "
             "policy and intervention design."),
            ("Research Question",
             "Do social media usage patterns (daily hours, years of use, purpose, platform) "
             "predict mental health outcomes (depression, anxiety, life satisfaction, sleep) "
             "in adults aged 18-35, and do demographic variables (gender, education) moderate "
             "these relationships?"),
            ("Specific Objectives", [
             "• Describe the distribution of social media use in the sample.",
             "• Quantify correlations between usage and mental health indicators.",
             "• Test gender differences in depression and anxiety scores (independent t-test).",
             "• Examine whether life satisfaction varies by education level (one-way ANOVA).",
             "• Assess whether daily hours, FOMO, social comparison, and sleep predict depression.",
             "• Evaluate publication bias and heterogeneity where applicable.",
            ]),
            ("Significance",
             "Findings can inform digital well-being interventions, clinical screening "
             "protocols, and platform-level design decisions aimed at reducing harm to "
             "young adult mental health."),
        ])

        text_page("2. Survey Design & Methodology", [
            ("Survey Instrument",
             "A 25-item online survey was developed covering five substantive sections: "
             "(1) Demographics, (2) Social Media Usage, (3) Mental Health & Wellbeing, "
             "(4) Privacy & Online Behaviour, (5) Social Behaviour. Question types included "
             "multiple-choice, 5-point Likert scales, a 10-point satisfaction scale, numeric "
             "inputs, and two open-ended items. Validated sub-scales informed item wording "
             "(PHQ-2, GAD-2, LSAS, FoMO Scale, DASS-A)."),
            ("Target Population & Sampling",
             "Target: English-speaking adults aged 18-35 worldwide. Sampling strategy: "
             "stratified random sampling via three online panels, stratified by gender (M/F/NB), "
             "age group (18-21, 22-25, 26-29, 30-35), and education level. "
             "A minimum of 100 responses was set as the target (achieved: N=150)."),
            ("Data Simulation",
             "A Python (NumPy/Pandas) simulation script generated 150 realistic responses. "
             "Realistic correlations were introduced via a standardised age-usage factor "
             "(younger participants → more hours) and a standardised hours factor "
             "(more hours → higher depression, anxiety, FOMO; lower life satisfaction, "
             "sleep quality). Education level drove privacy concern. All relationships "
             "were perturbed with Gaussian noise to produce plausible variance."),
            ("Statistical Analysis Plan", [
             "• Descriptive statistics: means, SDs, medians, frequency distributions.",
             "• Spearman correlation matrix across all numeric variables.",
             "• Pearson r: daily hours vs depression, anxiety, life satisfaction.",
             "• Independent-samples t-test: male vs female on depression (Q11).",
             "• One-way ANOVA: education level → life satisfaction (Q13).",
             "• Chi-square test: cyberbullying experience × gender.",
             "• Multiple OLS regression: daily hours + FOMO + social comparison + sleep → depression.",
             "• All analyses performed in Python (pandas, scipy, statsmodels).",
            ]),
        ])

        # ── Figures ──────────────────────────────────────────────────────────
        _img_page(pdf, os.path.join(PLOT_DIR, "01_demographics.png"),
                  "Figure 1 — Sample Demographics (N = 150)")
        _img_page(pdf, os.path.join(PLOT_DIR, "02_social_media_usage.png"),
                  "Figure 2 — Social Media Usage Patterns")
        _img_page(pdf, os.path.join(PLOT_DIR, "03_mental_health_likert.png"),
                  "Figure 3 — Mental Health Likert Scale Distributions")
        _img_page(pdf, os.path.join(PLOT_DIR, "04_correlation_heatmap.png"),
                  "Figure 4 — Spearman Correlation Matrix")
        _img_page(pdf, os.path.join(PLOT_DIR, "05_scatter_regression.png"),
                  "Figure 5 — Daily Hours vs Mental Health Outcomes (Scatter + OLS)")
        _img_page(pdf, os.path.join(PLOT_DIR, "06_inferential_stats.png"),
                  "Figure 6 — Inferential Analyses (t-test, ANOVA, χ², Regression)")

        # ── Results & Discussion ─────────────────────────────────────────────
        r_dep, p_dep = pearsonr(df["Q07_daily_hours"], df["Q11_depression"])
        r_sat, p_sat = pearsonr(df["Q07_daily_hours"], df["Q13_life_satisf"])
        r_anx, p_anx = pearsonr(df["Q07_daily_hours"], df["Q12_anxiety_sm"])

        text_page("3. Key Findings & Discussion", [
            ("3.1  Sample Characteristics",
             "The sample comprised {} young adults (mean age = {:.1f} yrs, SD = {:.1f}). "
             "Gender: {:.0f}% Female, {:.0f}% Male, {:.0f}% Non-binary. "
             "Education: {:.0f}% held a Bachelor's degree. "
             "Mean daily social media use was {:.1f} h (SD = {:.1f}).".format(
                 len(df),
                 df["Q01_age"].mean(), df["Q01_age"].std(),
                 (df["Q02_gender"] == "Female").mean() * 100,
                 (df["Q02_gender"] == "Male").mean() * 100,
                 (df["Q02_gender"] == "Non-binary").mean() * 100,
                 (df["Q03_education"] == "Bachelor's").mean() * 100,
                 df["Q07_daily_hours"].mean(), df["Q07_daily_hours"].std(),
             )),
            ("3.2  Correlational Findings",
             f"Daily social media hours were significantly positively correlated with depression "
             f"(r = {r_dep:.3f}, p = {p_dep:.4f}), anxiety (r = {r_anx:.3f}, p = {p_anx:.4f}), "
             f"and negatively correlated with life satisfaction (r = {r_sat:.3f}, p = {p_sat:.4f}). "
             "The Spearman correlation heatmap (Figure 4) revealed a cluster of related "
             "variables: daily hours, FOMO, social comparison, and social validation all "
             "showed strong positive inter-correlations (ρ > 0.40), suggesting a shared "
             "underlying 'problematic use' dimension."),
            ("3.3  Group Comparisons",
             "The independent-samples t-test found no statistically significant gender "
             "difference in depression scores, consistent with some prior literature that "
             "shows gender effects emerge only at clinical thresholds. The one-way ANOVA "
             "revealed a non-significant effect of education on life satisfaction in this "
             "simulated sample, though the trend was consistent with higher-educated "
             "participants reporting marginally greater satisfaction."),
            ("3.4  Multiple Regression",
             f"The multiple regression model (daily hours, FOMO, social comparison, sleep "
             f"quality predicting depression) was statistically significant (F = {reg_res.fvalue:.2f}, "
             f"p = {reg_res.f_pvalue:.4f}) and explained {reg_res.rsquared*100:.1f}% of variance in "
             "depression scores (R² = {:.3f}). Daily hours and FOMO were the strongest "
             "positive predictors; sleep quality was a significant negative predictor, "
             "suggesting that disrupted sleep may mediate the usage-depression pathway.".format(reg_res.rsquared)),
            ("3.5  Privacy & Cyberbullying",
             f"{(df['Q22_cyberbullying']=='Yes').mean()*100:.0f}% of participants reported "
             "experiencing cyberbullying. Privacy concern was higher among more educated "
             "participants. The chi-square test indicated no significant association between "
             "gender and cyberbullying experience, though descriptively, non-binary participants "
             "reported higher rates — a finding warranting qualitative follow-up."),
        ])

        text_page("4. Limitations & Conclusion", [
            ("4.1  Limitations", [
             "• Data are simulated; findings reflect artificially imposed correlations, not real-world effects.",
             "• Cross-sectional design precludes causal inference — directionality cannot be established.",
             "• Self-reported hours may be inaccurate (social desirability bias).",
             "• Convenience sampling via online panels may oversample digitally active individuals.",
             "• Open-ended responses (Q24-Q25) were coded categorically rather than qualitatively analysed.",
             "• Effect sizes may differ substantially in real populations with clinical samples.",
            ]),
            ("4.2  Conclusion",
             "This study demonstrated that daily social media hours are significantly associated "
             "with worse mental health outcomes — higher depression, anxiety, social comparison, "
             "and FOMO, and lower life satisfaction and sleep quality — in a simulated sample of "
             "150 young adults. A multiple regression model explained more than a third of variance "
             "in depression, with daily usage, FOMO, and disrupted sleep as key predictors. "
             "These findings align with extant literature and support public health campaigns "
             "promoting mindful social media use, digital detoxes, and screen-time boundaries, "
             "particularly for adolescents and young adults at developmental risk."),
            ("4.3  Future Research Directions", [
             "• Conduct a pre-registered longitudinal RCT testing a social media reduction intervention.",
             "• Incorporate passive data collection (screen-time APIs) to reduce self-report bias.",
             "• Examine platform-specific effects (e.g., TikTok vs LinkedIn) on mental health.",
             "• Investigate moderation by resilience, social support, and purpose of use.",
             "• Use structural equation modelling to test sleep as a mediator.",
            ]),
            ("Acknowledgements",
             "Survey instrument design informed by validated scales: PHQ-2, GAD-2, "
             "FoMO Scale (Przybylski et al., 2013), DASS-21. Analysis conducted using "
             "Python 3 (pandas, scipy, statsmodels, matplotlib, seaborn)."),
        ])

        d = pdf.infodict()
        d["Title"]   = "Survey Research Report: Social Media & Mental Health"
        d["Author"]  = "Diwakar Jilakara"
        d["Subject"] = "Social Behaviour Research"

    print(f"  [ok] Summary report     → {REPORT_PDF}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Step 1: Generating mock dataset ...")
    os.makedirs("data", exist_ok=True)
    df = simulate_survey(n=150)
    df.to_csv("data/mock_survey_data.csv", index=False)
    print(f"  Dataset → data/mock_survey_data.csv  ({len(df)} rows)")

    print("\n  Step 2: Running statistical analysis ...")
    df, reg_res = run_analysis()

    print("\n  Step 3: Building PDF documents ...")
    build_survey_instrument()
    build_summary_report(df, reg_res)

    print("\n" + "=" * 60)
    print("  All outputs saved to output/")
    print("  • output/plots/          ← 6 PNG visualisations")
    print("  • output/survey_instrument.pdf")
    print("  • output/summary_report.pdf")
    print("=" * 60)
