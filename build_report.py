import glob, os, joblib
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS = os.path.join(ROOT, "Charts_for_Report")
metrics_path = os.path.join(ROOT, "metrics.joblib")
metrics = joblib.load(metrics_path) if os.path.exists(metrics_path) else {}

doc = Document()
for s in doc.sections:
    s.top_margin = Inches(1.0); s.bottom_margin = Inches(1.0)
    s.left_margin = Inches(1.0); s.right_margin = Inches(1.0)
    s.different_first_page_header_footer = False
    p = s.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    fld1 = OxmlElement("w:fldSimple"); fld1.set(qn("w:instr"), "PAGE")
    r._r.append(fld1)

style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(12)
style.paragraph_format.line_spacing = 1.5

def add_caption(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.add_run(text).italic = True

def add_table_title(text):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.add_run(text).bold = True

sections = [
    ("1. Title Page", "AI-ML-045: Turbofan Engine Degradation Prediction Using Machine Learning\nNASA CMAPSS FD004 | Lasso vs Ridge Regression | Flask Deployment\nStudent: KALIDOSS R | ID: DAS016881"),
    ("2. Declaration + Acknowledgement", "Declaration of original internship work under DATA ALCOTT SYSTEMS guidelines and acknowledgement of faculty support."),
    ("3. Abstract", "Predictive maintenance system estimating Remaining Useful Life (RUL) on NASA CMAPSS FD004 using rolling statistics, operational interactions, StandardScaler, and Lasso (alpha=1.0) vs Ridge (alpha=0.1) with 5-fold CV."),
    ("4. Table of Contents", "Sections 1 to 18 covering title, abstract, architecture, methodology, results, conclusion, references, and dataset link."),
    ("5. List of Abbreviations, Figures, Tables", "RUL: Remaining Useful Life; CV: Cross-Validation; RMSE: Root Mean Square Error; MAE: Mean Absolute Error."),
    ("6. Introduction", "Turbofan engines require accurate RUL forecasting to prevent unplanned downtime and optimize maintenance schedules."),
    ("7. Problem Statement", "Predict engine RUL from 21 sensors and 3 operational settings across FD004 trajectories with high generalization."),
    ("8. Existing System", "Fixed-interval maintenance and manual threshold monitoring often cause premature replacements or failures."),
    ("9. Proposed System (Flowchart + Architecture)", "End-to-end pipeline: FD004 ingestion -> RUL target -> rolling/interaction features -> StandardScaler -> Lasso/Ridge -> Flask app."),
    ("10. Objectives", "Engineer derived features, achieve strong R2 via 5-fold CV, compare Lasso vs Ridge, and deploy Flask single/batch RUL scoring."),
    ("11. Scope of Work", "Data preprocessing, feature engineering, model training, chart generation, Flask web app, 18-section report, and ZIP submission."),
    ("12. Literature Survey", "Regularized linear models (L1/L2) and rolling temporal features in prognostic health management."),
    ("13. Methodology", "RUL = max_time - current_time; 5-cycle rolling mean/std/diff per sensor; op_setting interactions; 80/20 split; 5-fold CV."),
    ("14. Results and Discussion (all charts + screenshots)", "Quantitative comparison of Lasso (alpha=1.0) and Ridge (alpha=0.1) on holdout test and 5-fold CV."),
    ("15. Conclusion", "Ridge and Lasso pipelines were trained, evaluated, visualized, and integrated into a Flask RUL application."),
    ("16. Future Scope", "Explore non-linear ensembles, fleet telemetry streaming, and automated alert thresholds."),
    ("17. References", "NASA Prognostics Center CMAPSS FD004 documentation; scikit-learn & Flask documentation."),
    ("18. Dataset Link (last section)", "NASA CMAPSS FD004 Dataset: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps (verify exact mirror URL before submission)."),
]

for title, body in sections:
    doc.add_heading(title, level=1)
    for line in body.split("\n"):
        doc.add_paragraph(line)
    if title.startswith("9."):
        add_table_title("Table 9.1: System Architecture Stages")
        t = doc.add_table(rows=5, cols=2)
        rows = [("Stage 1", "Load FD004 & compute RUL"), ("Stage 2", "Rolling + interaction features"), ("Stage 3", "Scale & train Lasso/Ridge"), ("Stage 4", "Flask single/batch RUL + HTML report")]
        for i, (a, b) in enumerate(rows):
            t.rows[i].cells[0].text, t.rows[i].cells[1].text = a, b
    if title.startswith("14."):
        add_table_title("Table 14.1: Model Evaluation Metrics")
        t = doc.add_table(rows=1 + len(metrics), cols=5)
        for j, h in enumerate(["Model", "CV R2 Mean", "Test R2", "RMSE", "MAE"]):
            t.rows[0].cells[j].text = h
        for i, (k, v) in enumerate(metrics.items(), start=1):
            t.rows[i].cells[0].text = k
            t.rows[i].cells[1].text = f"{v['cv_r2_mean']:.4f}"
            t.rows[i].cells[2].text = f"{v['test_r2']:.4f}"
            t.rows[i].cells[3].text = f"{v['rmse']:.2f}"
            t.rows[i].cells[4].text = f"{v['mae']:.2f}"
        imgs = sorted(glob.glob(os.path.join(CHARTS, "*.png")))
        for idx, img in enumerate(imgs, start=1):
            doc.add_picture(img, width=Inches(5.8))
            add_caption(f"Figure 14.{idx}: {os.path.basename(img)}")
        screens = sorted(
            glob.glob(os.path.join(os.path.expanduser("~"), "Pictures", "Screenshots", "*.png"))
            + glob.glob(os.path.join(os.path.expanduser("~"), "OneDrive", "Pictures", "Screenshots", "*.png"))
        )[:4]
        for idx, sc in enumerate(screens, start=1):
            doc.add_picture(sc, width=Inches(5.8))
            add_caption(f"Figure 14.S{idx}: Flask App Screenshot ({os.path.basename(sc)})")

out_docx = os.path.join(ROOT, "AI_ML_045_DAS016881_Kalidoss_Report.docx")
doc.save(out_docx)
print("DOCX_READY:", out_docx)
