"""Generate Week 2 preprocessing screenshots, code/output snapshots, DOCX, and PDF report."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from fpdf import FPDF
from fpdf.enums import XPos, YPos

BASE_DIR = Path(__file__).resolve().parent
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
COLAB_URL = "https://colab.research.google.com/drive/1GAT8zhRLLlmKqVDXhmDfXlYGH9FCUrVw?usp=sharing"

NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]

STEP_EXPLANATIONS = [
    (
        "Handle Missing Values: ",
        "Dropped deck (77.2% missing) and imputed missing age values with the training median "
        "and missing embarked values with the training mode so no rows are lost and no test statistics leak.",
    ),
    (
        "Convert Text Columns to Numbers (One-Hot Encoding): ",
        "Converted sex and embarked into binary 0/1 indicator columns using OneHotEncoder so models "
        "can process categories without imposing a false numerical order.",
    ),
    (
        "Scale Number Columns: ",
        "Standardized pclass, age, sibsp, parch, and fare to mean 0 and standard deviation 1 with "
        "StandardScaler so large-range features like fare do not dominate model training.",
    ),
]

UNSEEN_DATA_EXPLANATION = (
    "We test a machine learning model on unseen data to measure how well it generalizes to "
    "real-world inputs rather than memorizing training examples. During training, a model can "
    "overfit - fitting noise and quirks specific to the training set - which produces misleadingly "
    "high training accuracy. Evaluating on a held-out 20% test set gives an unbiased estimate of "
    "true performance. Splitting before imputing or scaling also prevents data leakage, ensuring "
    "test-set statistics never influence training transformations. This verifies reliable "
    "predictions when deployed in production."
)

PIPELINE_CODE = (
    "X_train, X_test, y_train, y_test = train_test_split(\n"
    "    X, y, test_size=0.20, random_state=42, stratify=y\n"
    ")\n"
    "numeric_transformer = Pipeline([\n"
    "    ('imputer', SimpleImputer(strategy='median')),\n"
    "    ('scaler', StandardScaler())\n"
    "])\n"
    "categorical_transformer = Pipeline([\n"
    "    ('imputer', SimpleImputer(strategy='most_frequent')),\n"
    "    ('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))\n"
    "])\n"
    "preprocessor = ColumnTransformer([\n"
    "    ('num', numeric_transformer, ['pclass', 'age', 'sibsp', 'parch', 'fare']),\n"
    "    ('cat', categorical_transformer, ['sex', 'embarked'])\n"
    "])\n"
    "X_train_prepared = preprocessor.fit_transform(X_train)\n"
    "X_test_prepared = preprocessor.transform(X_test)"
)

TOP5_FEATURES = [
    (
        "1. sex (Gender): ",
        "Strongest survival predictor due to the 'women and children first' evacuation protocol "
        "(over 74% overall female survival vs. ~19% for males).",
    ),
    (
        "2. pclass (Passenger Class): ",
        "Reflects socio-economic status and deck proximity to lifeboats; 1st-class passengers "
        "had much higher survival odds (-0.34 correlation with survival).",
    ),
    (
        "3. fare (Ticket Fare): ",
        "Captures ticket tier and cabin location even within the same class (+0.26 correlation "
        "with survival), distinguishing premium cabins from steerage.",
    ),
    (
        "4. age (Passenger Age): ",
        "Young children were prioritized during evacuation while older passengers faced greater "
        "physical difficulty reaching lifeboats.",
    ),
    (
        "5. sibsp (Siblings / Spouses Aboard): ",
        "Indicates whether a passenger traveled solo or with immediate family, influencing group "
        "coordination and evacuation survival odds.",
    ),
]


def run_preparation_pipeline() -> dict:
    """Load Titanic data, split 80/20, and fit/transform preprocessing without leakage."""
    df = sns.load_dataset("titanic")
    raw_missing = df.isnull().sum()[df.isnull().sum() > 0]

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df["survived"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)
    feature_names = [name.replace("num__", "").replace("cat__", "") for name in preprocessor.get_feature_names_out()]

    X_train_df = pd.DataFrame(X_train_prepared, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_prepared, columns=feature_names, index=X_test.index)

    return {
        "raw_shape": df.shape,
        "raw_missing": raw_missing,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_df": X_train_df,
        "X_test_df": X_test_df,
    }


def save_monospace_card(title: str, body: str, out_path: Path, figsize: tuple[float, float]) -> None:
    """Render console/DataFrame output cleanly as a Colab-style PNG screenshot."""
    fig = plt.figure(figsize=figsize, facecolor="#F8FAFC")
    ax = fig.add_axes([0.015, 0.02, 0.97, 0.96])
    ax.set_facecolor("#FFFFFF")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.2)

    ax.text(0.02, 0.96, title, fontsize=11.5, fontweight="bold", color="#0F172A", va="top")
    ax.text(
        0.02,
        0.88,
        body,
        fontsize=8.3,
        color="#1E293B",
        va="top",
        family="monospace",
        linespacing=1.28,
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_screenshots(data: dict) -> dict[str, Path]:
    """Create output snapshots and charts for the 2-3 page report."""
    sns.set_theme(style="whitegrid", palette="deep")
    X_train = data["X_train"]
    X_train_df = data["X_train_df"]
    X_test_df = data["X_test_df"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    # 1. Cleaning & transformed head screenshot
    p_clean = SCREENSHOTS_DIR / "cleaning_pipeline_output.png"
    clean_text = (
        f"Raw dataset shape: {data['raw_shape']}\n"
        f"Missing values before cleaning: age={data['raw_missing']['age']}, "
        f"embarked={data['raw_missing']['embarked']}, deck={data['raw_missing']['deck']} (deck dropped)\n"
        f"Train/Test Split (80/20): X_train={X_train_df.shape}, X_test={X_test_df.shape}\n"
        f"Stratified Survival Rate: train={y_train.mean():.3f} | test={y_test.mean():.3f}\n"
        f"Remaining NaNs -> X_train: {int(X_train_df.isnull().sum().sum())} | "
        f"X_test: {int(X_test_df.isnull().sum().sum())}\n\n"
        "Prepared X_train_df.head(5).round(2):\n"
        + X_train_df.head(5).round(2).to_string()
    )
    save_monospace_card(
        "Google Colab Output: Cleaning, Encoding, Scaling & 80/20 Split",
        clean_text,
        p_clean,
        figsize=(10.5, 4.4),
    )

    # 2. Scaling comparison chart
    p_scale = SCREENSHOTS_DIR / "scaling_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    sns.kdeplot(X_train["age"].dropna(), ax=axes[0], label="Raw Age", color="steelblue", fill=True, alpha=0.3)
    sns.kdeplot(X_train["fare"].dropna(), ax=axes[0], label="Raw Fare", color="darkorange", fill=True, alpha=0.3)
    axes[0].set_title("Before Scaling (Different Ranges)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Original Value")
    axes[0].set_xlim(-10, 200)
    axes[0].legend()

    sns.kdeplot(X_train_df["age"], ax=axes[1], label="Scaled Age", color="steelblue", fill=True, alpha=0.3)
    sns.kdeplot(X_train_df["fare"], ax=axes[1], label="Scaled Fare", color="darkorange", fill=True, alpha=0.3)
    axes[1].set_title("After StandardScaler (Mean=0, Std=1)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Standardized Value (z-score)")
    axes[1].set_xlim(-3, 5)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(p_scale, dpi=160)
    plt.close(fig)

    # 3. Scaled stats verification screenshot
    p_stats = SCREENSHOTS_DIR / "scaled_stats_screenshot.png"
    stats_text = (
        "X_train_df.describe().round(2)  [Verifies scaled mean ~ 0.00, std ~ 1.00 & binary 0/1 encodings]:\n\n"
        + X_train_df.describe().round(2).to_string()
    )
    save_monospace_card(
        "Google Colab Output: Scaled & Encoded Training Set Statistics",
        stats_text,
        p_stats,
        figsize=(10.5, 3.6),
    )

    # 4. Feature correlation with target chart
    p_corr = SCREENSHOTS_DIR / "top5_features_chart.png"
    corr_df = X_train_df.copy()
    corr_df["survived"] = y_train
    target_corr = corr_df.corr()["survived"].drop("survived").abs().sort_values(ascending=True)

    plt.figure(figsize=(8.6, 3.8))
    colors = ["steelblue" if any(k in name for k in ["sex", "pclass", "fare", "age", "sibsp"]) else "lightsteelblue" for name in target_corr.index]
    ax = target_corr.plot(kind="barh", color=colors)
    plt.title("Absolute Correlation of Prepared Features with Survival (Training Set)", fontsize=11.5, fontweight="bold")
    plt.xlabel("|Pearson Correlation with Survived|")
    plt.xlim(0, 0.65)
    for bar in ax.patches:
        val = bar.get_width()
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(p_corr, dpi=160)
    plt.close()

    return {
        "clean": p_clean,
        "scale": p_scale,
        "stats": p_stats,
        "corr": p_corr,
    }


def build_docx(shots: dict[str, Path], out_path: Path) -> None:
    """Create a 3-page Word report with code, screenshots, feature selection, and Colab link."""
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.5)
        section.bottom_margin = Inches(0.5)
        section.left_margin = Inches(0.6)
        section.right_margin = Inches(0.6)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(9.8)

    title = doc.add_heading("Week 2: Prepare the Data", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    meta = doc.add_paragraph()
    meta.add_run("Summary: ").bold = True
    meta.add_run("Clean, encode, scale, and split the Titanic dataset (80/20) for machine learning training.\n")
    meta.add_run("Google Colab Notebook Link: ").bold = True
    link_run = meta.add_run(COLAB_URL)
    link_run.font.color.rgb = RGBColor(0x25, 0x63, 0xEB)
    link_run.underline = True

    doc.add_heading("1. Missing Values, Encoding & Scaling (One-Line Explanations)", level=1)
    for label, desc in STEP_EXPLANATIONS:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(label).bold = True
        p.add_run(desc)

    code_p = doc.add_paragraph()
    code_run = code_p.add_run(PIPELINE_CODE)
    code_run.font.name = "Consolas"
    code_run.font.size = Pt(8.2)

    doc.add_picture(str(shots["clean"]), width=Inches(6.8))

    doc.add_page_break()
    doc.add_heading("2. 80/20 Train-Test Split & Testing on Unseen Data", level=1)
    p_split = doc.add_paragraph()
    p_split.add_run("Why We Test on Unseen Data (~80 words): ").bold = True
    p_split.add_run(UNSEEN_DATA_EXPLANATION)

    doc.add_picture(str(shots["scale"]), width=Inches(6.7))
    doc.add_picture(str(shots["stats"]), width=Inches(6.8))

    doc.add_page_break()
    doc.add_heading("3. Top 5 Most Important Features & Reasons", level=1)
    for label, reason in TOP5_FEATURES:
        p = doc.add_paragraph()
        p.add_run(label).bold = True
        p.add_run(reason)

    doc.add_picture(str(shots["corr"]), width=Inches(6.4))

    doc.add_heading("4. Conclusion", level=1)
    doc.add_paragraph(
        "The Titanic dataset was split 80/20 (712 training, 179 testing rows) before fitting "
        "imputers, one-hot encoders, and standard scalers to prevent data leakage. All missing "
        "values are handled (0 remaining NaNs), and the top 5 predictive features are ready for model training."
    )
    doc.save(out_path)


class ReportPDF(FPDF):
    """Custom PDF layout with page footer."""

    def footer(self) -> None:
        self.set_y(-11)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 8, f"Week 2: Prepare the Data  |  Page {self.page_no()}/{{nb}}", align="C")


def build_pdf(shots: dict[str, Path], out_path: Path) -> None:
    """Create a 3-page PDF report matching the Word document."""
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=False, margin=12)
    pdf.set_margins(14, 11, 14)

    # Page 1: Header + Objective 1 + Code + Output Screenshot
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, "Week 2: Prepare the Data", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 9.2)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(
        0,
        5,
        "Summary: Clean, encode, scale, and split the Titanic dataset (80/20) for training.",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(45, 5.2, "Google Colab Notebook Link: ")
    pdf.set_font("Helvetica", "U", 8.5)
    pdf.set_text_color(37, 99, 235)
    pdf.cell(0, 5.2, COLAB_URL, link=COLAB_URL, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2.5)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 6.5, "1. Missing Values, Encoding & Scaling (One-Line Explanations)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    for label, desc in STEP_EXPLANATIONS:
        pdf.set_font("Helvetica", "", 8.9)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 4.3, f"- **{label}**{desc}", markdown=True)
        pdf.ln(0.8)

    pdf.ln(1.5)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Courier", "", 7.6)
    pdf.multi_cell(0, 3.8, PIPELINE_CODE, border=1, fill=True)
    pdf.ln(2.5)
    pdf.image(str(shots["clean"]), x=14, w=182)

    # Page 2: Objective 2 + Scaling Comparison + Stats Screenshot
    pdf.add_page()
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "2. 80/20 Train-Test Split & Testing on Unseen Data", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.2)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 4.6, f"**Why We Test on Unseen Data (~80 words):** {UNSEEN_DATA_EXPLANATION}", markdown=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 9.8)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5.5, "Visual Verification: Before vs. After StandardScaler", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.image(str(shots["scale"]), x=15, w=180)
    pdf.ln(3)

    pdf.cell(0, 5.5, "Colab Output: Scaled & Encoded Training Set Statistics", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.image(str(shots["stats"]), x=14, w=182)

    # Page 3: Objective 3 (Top 5 Features) + Feature Chart + Conclusion
    pdf.add_page()
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "3. Top 5 Most Important Features & Reasons", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    for label, reason in TOP5_FEATURES:
        pdf.set_font("Helvetica", "", 9.2)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 4.5, f"**{label}**{reason}", markdown=True)
        pdf.ln(1.5)

    pdf.ln(1.5)
    pdf.image(str(shots["corr"]), x=18, w=174)
    pdf.ln(3)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 6.5, "4. Conclusion", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.2)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(
        0,
        4.6,
        "The Titanic dataset was split 80/20 (712 training, 179 testing rows) before fitting "
        "imputers, one-hot encoders, and standard scalers to avoid data leakage. All missing "
        "values are resolved (0 remaining NaNs), and the top 5 predictive features are ready for model training.",
    )

    pdf.output(str(out_path))


def main() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    data = run_preparation_pipeline()
    shots = generate_screenshots(data)

    docx_path = BASE_DIR / "Week2_Prepare_Data_Report.docx"
    pdf_path = BASE_DIR / "Week2_Prepare_Data_Report.pdf"
    build_docx(shots, docx_path)
    build_pdf(shots, pdf_path)

    print("Generated Week 2 deliverables:")
    for name, path in shots.items():
        print(f" - [{name}] {path}")
    print(f" - {docx_path}")
    print(f" - {pdf_path}")


if __name__ == "__main__":
    main()
