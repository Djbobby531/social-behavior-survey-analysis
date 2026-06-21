# Social Media & Mental Health Survey Analysis

A complete Python pipeline for designing a social behavior survey instrument, simulating realistic participant data, performing descriptive and inferential statistical analysis, and generating professional PDF deliverables.

---

## Research Question

> **"How does social media usage affect mental health outcomes (depression, anxiety, life satisfaction, sleep) among young adults aged 18–35?"**

---

## Key Results (N = 150 simulated participants)

| Finding | Value |
|---------|-------|
| Mean daily SM hours | 3.92 h (SD = 1.76) |
| Hours ↔ Depression | r = 0.647, p < 0.0001 |
| Hours ↔ Life Satisfaction | r = −0.754, p < 0.0001 |
| Regression R² | 0.430 (43% variance explained) |
| Cyberbullying reported | 34.7% of sample |
| Perceived negative impact | 40.7% of sample |

---

## Project Structure

```
.
├── simulate_data.py            # Generates mock_survey_data.csv (150 participants)
├── analyze_survey.py           # Descriptive + inferential analysis + 6 plots
├── generate_documents.py       # Builds all PDFs (runs the above automatically)
├── requirements.txt
├── data/
│   └── mock_survey_data.csv    # 150 rows × 26 variables
└── output/
    ├── plots/
    │   ├── 01_demographics.png
    │   ├── 02_social_media_usage.png
    │   ├── 03_mental_health_likert.png
    │   ├── 04_correlation_heatmap.png
    │   ├── 05_scatter_regression.png
    │   └── 06_inferential_stats.png
    ├── survey_instrument.pdf   # Full 25-question survey instrument
    └── summary_report.pdf      # 10-page analysis report with embedded figures
```

---

## Survey Instrument (25 Questions)

| Section | Questions | Types |
|---------|-----------|-------|
| 1. Demographics | Q1–Q5 | Multiple choice |
| 2. Social Media Usage | Q6–Q10 | Multiple choice, numeric |
| 3. Mental Health & Wellbeing | Q11–Q15 | Likert 1-5, rating 1-10 |
| 4. Privacy & Online Behaviour | Q16–Q18 | Likert 1-5, multiple choice |
| 5. Social Behaviour | Q19–Q23 | Likert 1-5, multiple choice |
| 6. Open-Ended | Q24–Q25 | Free text (coded) |

---

## Statistical Analyses Performed

| Analysis | Variables | Method |
|----------|-----------|--------|
| Descriptive stats | All 26 variables | Means, SDs, frequencies |
| Correlation matrix | 14 numeric variables | Spearman ρ heatmap |
| Scatter + regression | Hours → Depression/Anxiety/Satisfaction | Pearson r + OLS |
| Group comparison | Gender → Depression | Independent t-test |
| Group comparison | Education → Life Satisfaction | One-way ANOVA |
| Association | Cyberbullying × Gender | Chi-square test |
| Multiple regression | Hours + FOMO + Compare + Sleep → Depression | OLS (statsmodels) |

---

## Visualisations

| Figure | Content |
|--------|---------|
| Fig 1 | Demographics: age histogram, gender, education, employment |
| Fig 2 | SM usage: hours histogram, platform, purpose, hours by age group |
| Fig 3 | Mental health Likert stacked bar chart (6 constructs) |
| Fig 4 | Spearman correlation heatmap (14 × 14 matrix) |
| Fig 5 | Scatter plots: hours vs depression, anxiety, life satisfaction + OLS lines |
| Fig 6 | Inferential: t-test, ANOVA, FOMO scatter, Chi-square, regression coefficients |

---

## How to Run

```bash
# 1. Clone
git clone https://github.com/Djbobby531/social-behavior-survey-analysis.git
cd social-behavior-survey-analysis

# 2. Set up virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run everything (data simulation + analysis + PDFs)
python generate_documents.py

# Or run steps individually:
python simulate_data.py          # → data/mock_survey_data.csv
python analyze_survey.py         # → output/plots/*.png
```

All outputs are saved to `output/`.

---

## Dependencies

```
numpy >= 1.24
pandas >= 2.0
matplotlib >= 3.7
scipy >= 1.10
seaborn >= 0.12
statsmodels >= 0.14
```

---

## Author

**Diwakar Jilakara** — Research & Advanced Analytics Portfolio  
Email: diwakarjilakara@gmail.com
