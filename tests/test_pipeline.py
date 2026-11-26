"""Comprehensive automated tests for dynamic dataset discovery, pipeline logic, and Streamlit UI."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.clustering import evaluate_clustering_range, fit_clustering
from pipeline.data_manager import (
    DATASETS_DIR,
    delete_saved_dataset,
    discover_datasets,
    load_entry_dataframe,
    profile_dataset,
    read_tabular_bytes,
    save_dataset_to_collection,
    suggest_target_config,
)
from pipeline.eda import compute_categorical_summary, compute_hypothesis_tests, compute_numeric_summary
from pipeline.modeling import CLASSIFICATION_ALGOS, REGRESSION_ALGOS, train_and_evaluate_suite
from pipeline.narratives import (
    build_paper_checklist_rows,
    delete_custom_narrative,
    get_dataset_narrative,
    save_custom_narrative,
)
from pipeline.paper_export import build_paper_markdown, build_printable_html_report, df_to_latex_booktabs
from pipeline.preprocessing import prepare_data_bundle


class PipelineEndToEndTests(unittest.TestCase):
    """Test core logic across built-in, local, and newly saved arbitrary datasets."""

    def test_discover_datasets_and_source_links(self) -> None:
        entries = discover_datasets()
        names = [e.name for e in entries]
        self.assertIn("Students Performance in Exams (Kaggle)", names)
        self.assertIn("Student Alcohol Consumption (UCI - Simulated)", names)
        self.assertIn("Student Stress Factors (Kaggle - Simulated)", names)

        sp = next(e for e in entries if e.path and e.path.name == "StudentsPerformance.csv")
        self.assertEqual(sp.kind, "raw")
        self.assertEqual(
            sp.source_url,
            "https://www.kaggle.com/datasets/spscientist/students-performance-in-exams",
        )

    def test_universal_reader_formats(self) -> None:
        # Semicolon CSV
        csv_semi = b"nim;study_hours;gpa;status\n101;12;3.6;Lulus\n102;4;2.1;Gagal\n"
        df_semi = read_tabular_bytes(csv_semi, "data_semi.csv")
        self.assertEqual(df_semi.shape, (2, 4))
        self.assertEqual(list(df_semi.columns), ["nim", "study_hours", "gpa", "status"])

        # Disguised .xls containing CSV bytes
        csv_bytes = Path("data/raw/StudentsPerformance.csv").read_bytes()
        df_xls = read_tabular_bytes(csv_bytes, "disguised_export.xls")
        self.assertEqual(df_xls.shape, (1000, 8))

        # True .xlsx via openpyxl
        buf = io.BytesIO()
        pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]}).to_excel(buf, index=False, engine="openpyxl")
        df_xlsx = read_tabular_bytes(buf.getvalue(), "sample.xlsx")
        self.assertEqual(df_xlsx.shape, (3, 2))

    def test_dynamic_save_discover_and_delete(self) -> None:
        custom_df = pd.DataFrame(
            {
                "student_id": [f"S{i:03d}" for i in range(40)],
                "attendance": np.linspace(55, 98, 40),
                "hours_study": np.linspace(2, 15, 40),
                "region": ["Urban", "Rural"] * 20,
                "final_score": np.linspace(45, 95, 40),
            }
        )
        saved = save_dataset_to_collection(
            custom_df,
            display_name="__Test_Dynamic_Edu__",
            source="Unit Test",
            description="Dynamic persistence check",
            default_target="final_score",
        )
        try:
            entries = discover_datasets()
            found = [e for e in entries if e.dataset_id == saved.dataset_id]
            self.assertEqual(len(found), 1)
            loaded = load_entry_dataframe(found[0])
            self.assertEqual(loaded.shape, custom_df.shape)

            prof = profile_dataset(loaded)
            self.assertIn("student_id", prof.id_cols)
            sugg = suggest_target_config(loaded, prof, saved_default_target=found[0].default_target)
            self.assertEqual(sugg["target_col"], "final_score")
            self.assertEqual(sugg["threshold"], 60.0)
        finally:
            deleted = delete_saved_dataset(saved.dataset_id)
            self.assertTrue(deleted)
            entries_after = discover_datasets()
            self.assertFalse(any(e.dataset_id == saved.dataset_id for e in entries_after))

    def test_full_pipeline_students_performance_and_stress_and_regression(self) -> None:
        entries = {e.dataset_id: e for e in discover_datasets()}

        # 1. Binary Classification on StudentsPerformance.csv
        sp_entry = next(e for e in entries.values() if e.path and e.path.name == "StudentsPerformance.csv")
        df_sp = load_entry_dataframe(sp_entry)
        prof_sp = profile_dataset(df_sp)
        num_sum = compute_numeric_summary(df_sp, prof_sp.numeric_cols)
        cat_sum = compute_categorical_summary(df_sp, prof_sp.categorical_cols)
        self.assertEqual(len(num_sum), 3)
        self.assertEqual(len(cat_sum), 5)

        bundle_sp = prepare_data_bundle(
            df_source=df_sp,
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
        num_t, cat_t = compute_hypothesis_tests(
            bundle_sp.raw_cleaned_df,
            bundle_sp.y,
            "math score",
            bundle_sp.numeric_features,
            bundle_sp.categorical_features,
        )
        self.assertFalse(cat_t.empty)

        eval_df, best_k = evaluate_clustering_range(bundle_sp.cluster_ready_df.to_numpy(dtype=float), k_min=2, k_max=5)
        self.assertFalse(eval_df.empty)
        labels, centroids = fit_clustering(bundle_sp.cluster_ready_df.to_numpy(dtype=float), k=best_k)
        self.assertEqual(len(labels), len(bundle_sp.cluster_ready_df))
        self.assertEqual(centroids.shape[0], best_k)

        res_sp = train_and_evaluate_suite(
            prepared=bundle_sp,
            algo_choices=["Logistic Regression", "Random Forest", "SVM", "Gaussian Naive Bayes", "MLP Neural Net"],
            test_size=0.2,
            cv_folds=3,
            scaler_choice="StandardScaler",
            do_hyperparameter=True,
            balanced_weights=True,
        )
        self.assertEqual(len(res_sp["leaderboard"]), 5)
        self.assertFalse(res_sp["perm_importance"].empty)

        # 2. Multi-Class Classification on Student Stress Factors
        stress_entry = entries["builtin::stress"]
        df_stress = load_entry_dataframe(stress_entry)
        bundle_stress = prepare_data_bundle(
            df_source=df_stress,
            dataset_key=stress_entry.dataset_id,
            dataset_name=stress_entry.name,
            target_col="stress_level",
            task_type="Multi-Class Classification",
            threshold_val=0.0,
            positive_class="High",
            missing_strategy="Imputasi Median (Numerik) & Modus (Kategorikal)",
            remove_duplicates=False,
            drop_cols=[],
            encoding_method="Ordinal Encoding",
        )
        res_stress = train_and_evaluate_suite(
            prepared=bundle_stress,
            algo_choices=["Logistic Regression", "Random Forest"],
            test_size=0.2,
            cv_folds=3,
            scaler_choice="MinMaxScaler",
            do_hyperparameter=False,
            balanced_weights=False,
        )
        self.assertEqual(len(res_stress["leaderboard"]), 2)

        # 3. Regression on Student Alcohol Consumption (G3) + Missing Values handling
        alc_entry = entries["builtin::alcohol"]
        df_alc = load_entry_dataframe(alc_entry).copy()
        df_alc.loc[0:5, "absences"] = np.nan
        df_alc.loc[1:3, "school"] = np.nan
        bundle_reg = prepare_data_bundle(
            df_source=df_alc,
            dataset_key=alc_entry.dataset_id,
            dataset_name=alc_entry.name,
            target_col="G3",
            task_type="Regression",
            threshold_val=10.0,
            positive_class=None,
            missing_strategy="Imputasi Median (Numerik) & Modus (Kategorikal)",
            remove_duplicates=False,
            drop_cols=["G1", "G2"],
            encoding_method="One-Hot Encoding",
        )
        self.assertFalse(bundle_reg.X_raw.isna().any().any())
        res_reg = train_and_evaluate_suite(
            prepared=bundle_reg,
            algo_choices=["Ridge Regression", "Random Forest Regressor", "MLP Regressor"],
            test_size=0.2,
            cv_folds=3,
            scaler_choice="StandardScaler",
            do_hyperparameter=True,
            balanced_weights=False,
        )
        self.assertIn("R2 (Test)", res_reg["leaderboard"].columns)

        # 4. Paper Export (Markdown, LaTeX, HTML) & Narrative + Checklist
        narr_sp = get_dataset_narrative(sp_entry, df_sp, prof_sp, "math score")
        self.assertIn("KAGGLE PUBLIC BENCHMARK", narr_sp.provenance_badge)
        self.assertEqual(
            narr_sp.source_url,
            "https://www.kaggle.com/datasets/spscientist/students-performance-in-exams",
        )
        checklist = build_paper_checklist_rows(
            narrative=narr_sp,
            profile=prof_sp,
            prepared=bundle_sp,
            clustering_res={"algorithm": "K-Means", "k": best_k, "silhouette": 0.25},
            modeling_res=res_sp,
        )
        self.assertEqual(len(checklist), 11)

        md = build_paper_markdown(
            entry=sp_entry,
            profile=prof_sp,
            prepared=bundle_sp,
            eda_summary={"num_summary": num_sum, "cat_summary": cat_sum},
            eda_hyp={"group_col": "math score", "num_tests": num_t, "cat_tests": cat_t},
            clustering_res={
                "algorithm": "K-Means",
                "k": best_k,
                "recommended_k": best_k,
                "silhouette": 0.25,
                "davies_bouldin": 1.4,
                "pca_var_total": 0.45,
                "eval_table": eval_df,
                "chi2_p": 0.01,
            },
            modeling_res=res_sp,
            lang="id",
            narrative=narr_sp,
        )
        self.assertIn("Tabel Perbandingan Model", md)
        self.assertIn("Cerita Dataset", md)
        latex = df_to_latex_booktabs(res_sp["leaderboard"], "Model Comparison", "tab:models")
        self.assertIn(r"\toprule", latex)
        html_out = build_printable_html_report("Test Report", md, [("Leaderboard", res_sp["leaderboard"])])
        self.assertIn("<table", html_out)

    def test_custom_dataset_narrative_persistence(self) -> None:
        from pipeline.data_manager import DatasetEntry

        custom_df = pd.DataFrame(
            {
                "attendance_pct": np.linspace(50, 99, 30),
                "study_hours": np.linspace(1, 14, 30),
                "outcome": ["Pass" if i >= 15 else "Fail" for i in range(30)],
            }
        )
        prof = profile_dataset(custom_df)
        entry = DatasetEntry(
            dataset_id="__unit_custom_narr__",
            name="Dataset Riset Custom",
            kind="saved",
            source="Survei Internal",
            description="Data uji korelasi kehadiran dan jam belajar.",
        )
        auto_narr = get_dataset_narrative(entry, custom_df, prof, "outcome")
        self.assertIn("CUSTOM / DISCOVERED DATASET", auto_narr.provenance_badge)
        self.assertIn("Dataset Riset Custom", auto_narr.domain_story)

        save_custom_narrative(
            entry.dataset_id,
            {
                "title": "Studi Kehadiran Mahasiswa",
                "provenance_badge": "ORIGINAL SURVEY DATA",
                "domain_story": "Cerita khusus tentang survei kehadiran semester ganjil.",
            },
        )
        try:
            loaded_narr = get_dataset_narrative(entry, custom_df, prof, "outcome")
            self.assertTrue(loaded_narr.is_custom_saved)
            self.assertEqual(loaded_narr.title, "Studi Kehadiran Mahasiswa")
            self.assertEqual(loaded_narr.provenance_badge, "ORIGINAL SURVEY DATA")
        finally:
            delete_custom_narrative(entry.dataset_id)

    def test_unsupervised_only_mode(self) -> None:
        entries = {e.dataset_id: e for e in discover_datasets()}
        alc_entry = entries["builtin::alcohol"]
        df_alc = load_entry_dataframe(alc_entry)
        bundle_unsup = prepare_data_bundle(
            df_source=df_alc,
            dataset_key=alc_entry.dataset_id,
            dataset_name=alc_entry.name,
            target_col=None,
            task_type="Unsupervised Only",
            threshold_val=10.0,
            positive_class=None,
            missing_strategy="Imputasi Median (Numerik) & Modus (Kategorikal)",
            remove_duplicates=False,
            drop_cols=[],
            encoding_method="One-Hot Encoding",
        )
        self.assertIsNone(bundle_unsup.y)
        eval_df, best_k = evaluate_clustering_range(bundle_unsup.cluster_ready_df.to_numpy(dtype=float), k_min=2, k_max=4)
        self.assertFalse(eval_df.empty)
        self.assertGreaterEqual(best_k, 2)

    def test_streamlit_apptest_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest

        root_dir = Path(__file__).resolve().parent.parent
        at = AppTest.from_file(str(root_dir / "app.py"), default_timeout=45)
        at.run()
        self.assertFalse(at.exception, msg=f"Streamlit AppTest (app.py) raised exception: {at.exception}")

        # Verify Live Tutor pop-up opens on initial visit and advances steps cleanly
        self.assertEqual(at.session_state["tutor_step_idx"], 0)
        at.button(key="tutor_next").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["tutor_step_idx"], 1)
        at.button(key="tutor_prev").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["tutor_step_idx"], 0)
        # Close Live Tutor, then switch datasets cleanly without tutor re-opening
        at.button(key="tutor_done").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.session_state["tutor_open"])

        # Switch dynamically between datasets in the sidebar selectbox
        at.selectbox(key="sidebar_dataset_select").select("builtin::stress").run()
        self.assertFalse(at.exception, msg=f"Switching to builtin::stress failed: {at.exception}")
        self.assertFalse(at.session_state["tutor_open"])

        # Re-open Live Tutor via top stepper button
        at.button(key="btn_open_live_tutor_top").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["tutor_open"])
        at.button(key="tutor_done").click().run()
        self.assertFalse(at.exception)

        at.selectbox(key="sidebar_dataset_select").select("builtin::alcohol").run()
        self.assertFalse(at.exception, msg=f"Switching to builtin::alcohol failed: {at.exception}")

    def test_submission_artifacts_and_bare_launcher_guard(self) -> None:
        import app as app_module

        # Bare python import should report not inside Streamlit runtime
        self.assertFalse(app_module._is_running_in_streamlit())

        root_dir = Path(__file__).resolve().parent.parent
        required_files = [
            "app.py",
            "README.md",
            "requirements.txt",
            "run_app.bat",
            "data/raw/StudentsPerformance.csv",
            "paper/paper_ieee_ti_asyam.docx",
            "paper/paper_ieee_ti_asyam.pdf",
            "paper/paper_ieee_ti_asyam.md",
            "paper/paper_ieee_ti_asyam.html",
            "paper/tables_booktabs.tex",
        ]
        for rel in required_files:
            self.assertTrue((root_dir / rel).is_file(), msg=f"Missing required submission file: {rel}")


if __name__ == "__main__":
    unittest.main()
