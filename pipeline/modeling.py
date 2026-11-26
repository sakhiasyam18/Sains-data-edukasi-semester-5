"""Leakage-free supervised modeling, cross-validation, interpretability, and live prediction simulator."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_absolute_percentage_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from pipeline.preprocessing import PreparedPipelineData, build_sklearn_preprocessor
from pipeline.styles import ACADEMIC_PALETTE, HIGH_RES_PLOTLY_CONFIG, apply_academic_theme, render_callout

CLASSIFICATION_ALGOS = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
    "HistGradientBoosting",
    "SVM",
    "Decision Tree",
    "K-Nearest Neighbors",
    "Gaussian Naive Bayes",
    "MLP Neural Net",
]

REGRESSION_ALGOS = [
    "Ridge Regression",
    "Random Forest Regressor",
    "Gradient Boosting Regressor",
    "HistGradientBoosting Regressor",
    "SVR",
    "Decision Tree Regressor",
    "MLP Regressor",
]


def _make_estimator_and_grid(
    name: str,
    task_type: str,
    balanced_weights: bool,
    cal_cv: int = 3,
) -> tuple[Any, dict[str, list[Any]]]:
    cw = "balanced" if balanced_weights else None

    if task_type == "Regression":
        if name == "Ridge Regression":
            return Ridge(random_state=42), {"model__alpha": [0.1, 1.0, 10.0, 50.0]}
        if name == "Random Forest Regressor":
            return RandomForestRegressor(random_state=42), {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 10, None],
            }
        if name == "Gradient Boosting Regressor":
            return GradientBoostingRegressor(random_state=42), {
                "model__n_estimators": [50, 100],
                "model__learning_rate": [0.05, 0.1],
            }
        if name == "HistGradientBoosting Regressor":
            return HistGradientBoostingRegressor(random_state=42), {
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [4, 8, None],
            }
        if name == "SVR":
            return SVR(), {"model__C": [0.5, 1.0, 10.0], "model__kernel": ["rbf", "linear"]}
        if name == "MLP Regressor":
            return MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=1500, n_iter_no_change=15, tol=1e-3, random_state=42), {
                "model__alpha": [0.001, 0.05]
            }
        return DecisionTreeRegressor(random_state=42), {"model__max_depth": [3, 5, 8, None]}

    # Classification estimators
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=42, class_weight=cw), {
            "model__C": [0.05, 0.1, 1.0, 10.0]
        }
    if name == "Random Forest":
        return RandomForestClassifier(random_state=42, class_weight=cw), {
            "model__n_estimators": [100, 200],
            "model__max_depth": [4, 8, None],
        }
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=42), {
            "model__n_estimators": [50, 100],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        }
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(random_state=42, class_weight=cw), {
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [4, 8, None],
        }
    if name == "SVM":
        return (
            CalibratedClassifierCV(
                SVC(random_state=42, class_weight=cw),
                cv=max(2, cal_cv),
                ensemble=False,
            ),
            {
                "model__estimator__C": [0.1, 1.0, 10.0],
                "model__estimator__kernel": ["rbf", "linear"],
            },
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42, class_weight=cw), {
            "model__max_depth": [3, 5, 8, None],
            "model__criterion": ["gini", "entropy"],
        }
    if name == "K-Nearest Neighbors":
        return KNeighborsClassifier(), {
            "model__n_neighbors": [3, 5, 7, 11],
            "model__weights": ["uniform", "distance"],
        }
    if name == "MLP Neural Net":
        return MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1500, n_iter_no_change=15, tol=1e-3, random_state=42), {
            "model__alpha": [0.001, 0.05]
        }
    return GaussianNB(), {"model__var_smoothing": [1e-9, 1e-7, 1e-5]}


def train_and_evaluate_suite(
    prepared: PreparedPipelineData,
    algo_choices: list[str],
    test_size: float,
    cv_folds: int,
    scaler_choice: str,
    do_hyperparameter: bool,
    balanced_weights: bool,
) -> dict[str, Any]:
    """Train selected models inside leakage-free Pipelines and compute evaluation artifacts."""
    X_raw = prepared.X_raw
    y = prepared.y
    task_type = prepared.task_type

    if y is None or task_type == "Unsupervised Only":
        raise ValueError("Dataset berada pada mode Unsupervised Only. Pilih target di tab Preprocessing.")
    if X_raw.shape[1] < 1:
        raise ValueError("Tidak ada fitur tersisa untuk pemodelan. Kurangi kolom yang di-drop di tab Preprocessing.")
    if len(X_raw) < 12:
        raise ValueError("Minimal dibutuhkan 12 baris data untuk melakukan train/test split dan cross-validation.")

    is_classification = task_type in {"Binary Classification", "Multi-Class Classification"}
    if is_classification and y.nunique() < 2:
        raise ValueError("Kolom target hanya memiliki 1 kelas unik. Ubah ambang batas atau kolom target.")

    stratify_y = None
    if is_classification:
        min_cls_count = int(y.value_counts().min())
        if min_cls_count >= 2:
            stratify_y = y

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify_y,
    )

    if is_classification:
        min_train_cls = int(y_train.value_counts().min())
        effective_cv = max(2, min(cv_folds, min_train_cls)) if min_train_cls >= 2 else 2
        cv_splitter = (
            StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=42)
            if min_train_cls >= effective_cv
            else KFold(n_splits=min(effective_cv, len(X_train)), shuffle=True, random_state=42)
        )
    else:
        effective_cv = max(2, min(cv_folds, len(X_train)))
        cv_splitter = KFold(n_splits=effective_cv, shuffle=True, random_state=42)

    preprocessor = build_sklearn_preprocessor(
        numeric_features=prepared.numeric_features,
        categorical_features=prepared.categorical_features,
        encoding_method=prepared.encoding_method,
        scaler_choice=scaler_choice,
    )

    leaderboard_rows: list[dict[str, Any]] = []
    models_detail: dict[str, dict[str, Any]] = {}

    for name in algo_choices:
        cal_cv = min(3, max(2, int(y_train.value_counts().min()))) if is_classification else 3
        estimator, param_grid = _make_estimator_and_grid(name, task_type, balanced_weights, cal_cv=cal_cv)
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])

        t0 = time.perf_counter()
        best_params: dict[str, Any] | None = None
        if do_hyperparameter and param_grid:
            scoring_gs = "f1_macro" if is_classification else "r2"
            gs = GridSearchCV(pipe, param_grid=param_grid, cv=cv_splitter, scoring=scoring_gs, n_jobs=1, refit=True)
            gs.fit(X_train, y_train)
            best_pipe = gs.best_estimator_
            best_params = gs.best_params_
        else:
            best_pipe = pipe.fit(X_train, y_train)

        train_secs = time.perf_counter() - t0

        if is_classification:
            scoring_dict = {"acc": "accuracy", "f1_macro": "f1_macro"}
            if task_type == "Binary Classification":
                scoring_dict["roc_auc"] = "roc_auc"
            cv_res = cross_validate(best_pipe, X_train, y_train, cv=cv_splitter, scoring=scoring_dict, n_jobs=1)

            y_pred_train = best_pipe.predict(X_train)
            y_pred_test = best_pipe.predict(X_test)
            train_acc = float(accuracy_score(y_train, y_pred_train))
            acc = float(accuracy_score(y_test, y_pred_test))
            bal_acc = float(balanced_accuracy_score(y_test, y_pred_test))
            prec = float(precision_score(y_test, y_pred_test, average="macro", zero_division=0))
            rec = float(recall_score(y_test, y_pred_test, average="macro", zero_division=0))
            f1_mac = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))
            f1_wt = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
            mcc = float(matthews_corrcoef(y_test, y_pred_test))

            y_prob = None
            roc_auc = np.nan
            pr_auc = np.nan
            if hasattr(best_pipe, "predict_proba"):
                probs = best_pipe.predict_proba(X_test)
                if task_type == "Binary Classification" and probs.shape[1] == 2:
                    y_prob = probs[:, 1]
                    if y_test.nunique() == 2:
                        roc_auc = float(roc_auc_score(y_test, y_prob))
                        pr_auc = float(average_precision_score(y_test, y_prob))
                elif task_type == "Multi-Class Classification" and y_test.nunique() >= 3:
                    try:
                        roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
                    except Exception:
                        roc_auc = np.nan

            rep_dict = classification_report(y_test, y_pred_test, output_dict=True, zero_division=0)
            cm_labels = sorted(set(y_test) | set(y_pred_test))
            cm = confusion_matrix(y_test, y_pred_test, labels=cm_labels)

            row = {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Balanced Acc": round(bal_acc, 4),
                "Precision (Macro)": round(prec, 4),
                "Recall (Macro)": round(rec, 4),
                "F1-Score (Macro)": round(f1_mac, 4),
                "F1 (Weighted)": round(f1_wt, 4),
                "ROC-AUC": round(roc_auc, 4) if not pd.isna(roc_auc) else np.nan,
                "PR-AUC": round(pr_auc, 4) if not pd.isna(pr_auc) else np.nan,
                "MCC": round(mcc, 4),
                "CV Accuracy": round(float(cv_res["test_acc"].mean()), 4),
                "CV F1-Macro": round(float(cv_res["test_f1_macro"].mean()), 4),
                "Train Acc": round(train_acc, 4),
                "Waktu (s)": round(train_secs, 3),
            }
            leaderboard_rows.append(row)
            models_detail[name] = {
                "pipeline": best_pipe,
                "best_params": best_params,
                "metrics": row,
                "y_pred": y_pred_test,
                "y_prob": y_prob,
                "cv_acc_std": float(cv_res["test_acc"].std()),
                "cv_f1_std": float(cv_res["test_f1_macro"].std()),
                "report_df": pd.DataFrame(rep_dict).transpose().round(4),
                "cm": cm,
                "cm_labels": cm_labels,
            }
        else:
            cv_res = cross_validate(
                best_pipe,
                X_train,
                y_train,
                cv=cv_splitter,
                scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
                n_jobs=1,
            )
            y_pred_train = best_pipe.predict(X_train)
            y_pred_test = best_pipe.predict(X_test)
            r2_val = float(r2_score(y_test, y_pred_test))
            rmse_val = float(root_mean_squared_error(y_test, y_pred_test))
            mae_val = float(mean_absolute_error(y_test, y_pred_test))
            y_true_arr = np.asarray(y_test, dtype=float)
            y_pred_arr = np.asarray(y_pred_test, dtype=float)
            nonzero_mask = np.abs(y_true_arr) > 1e-8
            if nonzero_mask.any():
                mape_val = float(mean_absolute_percentage_error(y_true_arr[nonzero_mask], y_pred_arr[nonzero_mask])) * 100
            else:
                mape_val = np.nan

            row = {
                "Model": name,
                "R2 (Test)": round(r2_val, 4),
                "RMSE (Test)": round(rmse_val, 4),
                "MAE (Test)": round(mae_val, 4),
                "MAPE (%)": round(mape_val, 2) if not pd.isna(mape_val) else np.nan,
                "CV R2": round(float(cv_res["test_r2"].mean()), 4),
                "CV RMSE": round(float(-cv_res["test_rmse"].mean()), 4),
                "Train R2": round(float(r2_score(y_train, y_pred_train)), 4),
                "Waktu (s)": round(train_secs, 3),
            }
            leaderboard_rows.append(row)
            models_detail[name] = {
                "pipeline": best_pipe,
                "best_params": best_params,
                "metrics": row,
                "y_pred": y_pred_test,
                "y_prob": None,
            }

    leaderboard_df = pd.DataFrame(leaderboard_rows)
    sort_col = "F1-Score (Macro)" if is_classification else "R2 (Test)"
    leaderboard_df = leaderboard_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    best_model_name = str(leaderboard_df.iloc[0]["Model"])
    best_pipeline = models_detail[best_model_name]["pipeline"]

    # Model-agnostic Permutation Importance on test set (reports directly on raw columns!)
    perm_scoring = "f1_macro" if is_classification else "r2"
    try:
        perm_res = permutation_importance(
            best_pipeline,
            X_test,
            y_test,
            n_repeats=8,
            random_state=42,
            scoring=perm_scoring,
            n_jobs=1,
        )
        perm_df = pd.DataFrame(
            {
                "Fitur": X_raw.columns.tolist(),
                "Importance Mean": np.round(perm_res.importances_mean, 4),
                "Importance SD": np.round(perm_res.importances_std, 4),
            }
        ).sort_values("Importance Mean", ascending=False).reset_index(drop=True)
    except Exception:
        perm_df = pd.DataFrame()

    # Optional native feature importance / linear coefficients for best or LR/RF model
    lr_coef_df = pd.DataFrame()
    if "Logistic Regression" in models_detail and task_type == "Binary Classification":
        lr_pipe = models_detail["Logistic Regression"]["pipeline"]
        try:
            feat_names = lr_pipe.named_steps["prep"].get_feature_names_out()
            coefs = lr_pipe.named_steps["model"].coef_[0]
            lr_coef_df = pd.DataFrame(
                {
                    "Fitur Ter-encode": [f.split("__", 1)[-1] for f in feat_names],
                    "Koefisien (Log-Odds)": np.round(coefs, 4),
                    "Odds Ratio": np.round(np.exp(np.clip(coefs, -10, 10)), 4),
                    "|Koefisien|": np.round(np.abs(coefs), 4),
                }
            ).sort_values("|Koefisien|", ascending=False).reset_index(drop=True)
        except Exception:
            lr_coef_df = pd.DataFrame()

    return {
        "task_type": task_type,
        "leaderboard": leaderboard_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "models_detail": models_detail,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "effective_cv": effective_cv,
        "scaler_choice": scaler_choice,
        "do_hyperparameter": do_hyperparameter,
        "balanced_weights": balanced_weights,
        "perm_importance": perm_df,
        "lr_coefficients": lr_coef_df,
    }


def render_modeling_tab(
    prepared: PreparedPipelineData,
    test_size: float,
    cv_folds: int,
    scaler_choice: str,
    algo_choices: list[str],
    do_hyperparameter: bool,
    balanced_weights: bool,
) -> None:
    """Render the Supervised Modeling, Evaluation & Live What-If Predictor tab."""
    st.markdown('<div class="section-header">Pemodelan Prediktif, Evaluasi &amp; Interpretabilitas</div>', unsafe_allow_html=True)

    if prepared.task_type == "Unsupervised Only" or prepared.y is None:
        render_callout(
            "Mode Unsupervised Aktif",
            "Dataset saat ini disetel ke mode <strong>Unsupervised Only</strong>. "
            "Pilih kolom target dan mode <em>Binary Classification</em>, <em>Multi-Class</em>, atau <em>Regression</em> di tab <strong>Preprocessing</strong> untuk melatih model prediktif.",
            variant="info",
        )
        return

    if not algo_choices:
        render_callout("Pilih Algoritma", "Centang minimal 1 algoritma pada sidebar sebelah kiri.", variant="warning")
        return

    st.markdown(
        f"**Setup Eksperimen:** Tugas = `{prepared.task_type}` | Target = `{prepared.target_description}` | "
        f"Fitur = `{prepared.X_raw.shape[1]}` (`{prepared.encoding_method}`) | Scaler = `{scaler_choice}` | "
        f"Split = `{1 - test_size:.0%} / {test_size:.0%}`"
    )

    model_sig = (
        prepared.dataset_key,
        prepared.n_rows_after,
        prepared.task_type,
        prepared.target_description,
        tuple(prepared.dropped_cols),
        prepared.encoding_method,
        prepared.missing_strategy,
        prepared.remove_duplicates,
        tuple(algo_choices),
        test_size,
        cv_folds,
        scaler_choice,
        do_hyperparameter,
        balanced_weights,
    )
    if st.session_state.get("_modeling_cache_key") == model_sig and "modeling_results" in st.session_state:
        results = st.session_state["modeling_results"]
    else:
        with st.spinner("Melatih dan mengevaluasi seluruh model dalam Pipeline bebas data leakage..."):
            try:
                results = train_and_evaluate_suite(
                    prepared=prepared,
                    algo_choices=algo_choices,
                    test_size=test_size,
                    cv_folds=cv_folds,
                    scaler_choice=scaler_choice,
                    do_hyperparameter=do_hyperparameter,
                    balanced_weights=balanced_weights,
                )
            except Exception as exc:
                render_callout("Pemodelan Tidak Dapat Dijalankan", str(exc), variant="danger")
                return
        st.session_state["_modeling_cache_key"] = model_sig
        st.session_state["modeling_results"] = results

    lb = results["leaderboard"]
    best_name = results["best_model_name"]
    best_row = lb.iloc[0]
    is_cls = prepared.task_type != "Regression"

    # --- 1. LEADERBOARD & AUDIT ---
    st.markdown("#### 1. Model Leaderboard")
    if is_cls:
        styled_lb = lb.style.background_gradient(
            cmap="Greens", subset=["Accuracy", "F1-Score (Macro)"]
        ).format(
            {
                "Accuracy": "{:.4f}",
                "Balanced Acc": "{:.4f}",
                "Precision (Macro)": "{:.4f}",
                "Recall (Macro)": "{:.4f}",
                "F1-Score (Macro)": "{:.4f}",
                "F1 (Weighted)": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "PR-AUC": "{:.4f}",
                "MCC": "{:.4f}",
                "CV Accuracy": "{:.4f}",
                "CV F1-Macro": "{:.4f}",
                "Train Acc": "{:.4f}",
                "Waktu (s)": "{:.3f}",
            },
            na_rep="-",
        )
    else:
        styled_lb = lb.style.background_gradient(
            cmap="Greens", subset=["R2 (Test)"]
        ).format(
            {
                "R2 (Test)": "{:.4f}",
                "RMSE (Test)": "{:.4f}",
                "MAE (Test)": "{:.4f}",
                "MAPE (%)": "{:.2f}",
                "CV R2": "{:.4f}",
                "CV RMSE": "{:.4f}",
                "Train R2": "{:.4f}",
                "Waktu (s)": "{:.3f}",
            },
            na_rep="-",
        )

    st.dataframe(styled_lb, width="stretch", hide_index=True)

    c_dl_lb, c_note = st.columns([1, 2])
    with c_dl_lb:
        st.download_button(
            "Unduh Model Leaderboard (CSV)",
            data=lb.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"leaderboard_{prepared.dataset_key}.csv",
            mime="text/csv",
            key=f"dl_lb_{prepared.dataset_key}",
        )
    with c_note:
        metric_label = "F1-Score (Macro)" if is_cls else "R2 (Test)"
        st.success(
            f"Model terbaik: **{best_name}** — {metric_label} = **{best_row[metric_label]:.4f}** "
            f"(CV = {results['effective_cv']}-Fold)"
        )

    # Leakage / Overfitting Check (> 80% threshold per academic review)
    if is_cls:
        best_acc = float(best_row["Accuracy"])
        overfit_gap = float(best_row["Train Acc"] - best_row["Accuracy"])
        if best_acc > 0.90:
            render_callout(
                f"Peringatan Tinggi Data Leakage: Akurasi {best_acc:.2%} (> 90%)",
                "Skor uji melebihi 90%. Periksa kembali tab <strong>Preprocessing &rarr; Audit Data Leakage</strong> untuk memastikan tidak ada fitur bocor "
                "(seperti skor ujian semester berjalan <code>G1/G2</code> atau skor mata uji lain) yang ikut dilatih.",
                variant="danger",
            )
        elif best_acc > 0.80:
            render_callout(
                f"Audit Kewaspadaan Data Leakage: Akurasi {best_acc:.2%} (> 80%)",
                "Pada data pendidikan/perilaku dunia nyata, akurasi &gt; 80% patut diaudit ulang terhadap kemungkinan kebocoran fitur atau terlalu mudahnya separasi kelas. "
                "Catat alasan ilmiahnya pada pembahasan paper.",
                variant="warning",
            )
        elif overfit_gap > 0.15:
            render_callout(
                f"Indikasi Overfitting (Gap Train-Test = {overfit_gap:.2%})",
                f"Akurasi train ({best_row['Train Acc']:.2%}) jauh lebih tinggi daripada test ({best_acc:.2%}). "
                "Pertimbangkan mengaktifkan Hyperparameter Tuning, mengurangi kedalaman pohon, atau menambah data.",
                variant="warning",
            )
        else:
            render_callout(
                "Audit Generalisasi & Leakage Wajar",
                f"Akurasi test ({best_acc:.2%}) berada pada rentang realistis (&lt;= 80%) dengan gap train-test terkendali ({overfit_gap:+.2%}).",
                variant="success",
            )

    # --- 2. COMPARATIVE PUBLICATION PLOTS ---
    st.divider()
    st.markdown("#### 2. Perbandingan Visual Seluruh Model")

    if prepared.task_type == "Binary Classification":
        c_roc, c_pr = st.columns(2)
        y_test = results["y_test"]
        with c_roc:
            fig_roc = go.Figure()
            for idx, (m_name, det) in enumerate(results["models_detail"].items()):
                if det["y_prob"] is not None and y_test.nunique() == 2:
                    fpr, tpr, _ = roc_curve(y_test, det["y_prob"])
                    auc_val = det["metrics"]["ROC-AUC"]
                    fig_roc.add_trace(
                        go.Scatter(
                            x=fpr,
                            y=tpr,
                            mode="lines",
                            name=f"{m_name} (AUC={auc_val:.3f})",
                            line={"color": ACADEMIC_PALETTE[idx % len(ACADEMIC_PALETTE)], "width": 2.4},
                        )
                    )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline",
                    line={"dash": "dash", "color": "#94A3B8"},
                )
            )
            fig_roc.update_layout(
                title="Perbandingan Kurva ROC",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
            )
            apply_academic_theme(fig_roc, height=400)
            st.plotly_chart(fig_roc, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

        with c_pr:
            fig_pr = go.Figure()
            for idx, (m_name, det) in enumerate(results["models_detail"].items()):
                if det["y_prob"] is not None and y_test.nunique() == 2:
                    prec_c, rec_c, _ = precision_recall_curve(y_test, det["y_prob"])
                    ap_val = det["metrics"]["PR-AUC"]
                    fig_pr.add_trace(
                        go.Scatter(
                            x=rec_c,
                            y=prec_c,
                            mode="lines",
                            name=f"{m_name} (AP={ap_val:.3f})",
                            line={"color": ACADEMIC_PALETTE[idx % len(ACADEMIC_PALETTE)], "width": 2.4},
                        )
                    )
            fig_pr.update_layout(
                title="Perbandingan Precision-Recall Curve",
                xaxis_title="Recall",
                yaxis_title="Precision",
            )
            apply_academic_theme(fig_pr, height=400)
            st.plotly_chart(fig_pr, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)
    elif is_cls:
        melt_cls = lb.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Balanced Acc", "F1-Score (Macro)", "CV F1-Macro"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_cmp = px.bar(
            melt_cls,
            x="Model",
            y="Skor",
            color="Metrik",
            barmode="group",
            color_discrete_sequence=ACADEMIC_PALETTE,
            title="Perbandingan Metrik Evaluasi Multi-Class",
        )
        apply_academic_theme(fig_cmp, height=400)
        st.plotly_chart(fig_cmp, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)
    else:
        y_test = results["y_test"]
        best_pred = results["models_detail"][best_name]["y_pred"]
        c_reg1, c_reg2 = st.columns(2)
        with c_reg1:
            fig_avp = px.scatter(
                x=y_test,
                y=best_pred,
                opacity=0.7,
                labels={"x": "Nilai Aktual", "y": "Prediksi Model"},
                title=f"Aktual vs Prediksi — {best_name}",
                color_discrete_sequence=["#1D4ED8"],
            )
            min_v = float(min(np.min(y_test), np.min(best_pred)))
            max_v = float(max(np.max(y_test), np.max(best_pred)))
            fig_avp.add_trace(
                go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines", name="Ideal (y=x)", line={"dash": "dash", "color": "#DC2626"})
            )
            apply_academic_theme(fig_avp, height=390)
            st.plotly_chart(fig_avp, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)
        with c_reg2:
            residuals = np.array(y_test) - np.array(best_pred)
            fig_res = px.histogram(
                x=residuals,
                nbins=25,
                labels={"x": "Residual (Aktual - Prediksi)"},
                title=f"Distribusi Residual — {best_name}",
                color_discrete_sequence=["#0D9488"],
            )
            apply_academic_theme(fig_res, height=390)
            st.plotly_chart(fig_res, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

    # --- 3. PER-MODEL DETAILED BREAKDOWN ---
    if is_cls:
        st.divider()
        st.markdown("#### 3. Detail Confusion Matrix &amp; Classification Report per Model")
        model_tabs = st.tabs(list(results["models_detail"].keys()))
        for tab_obj, (m_name, det) in zip(model_tabs, results["models_detail"].items()):
            with tab_obj:
                if det["best_params"]:
                    st.caption(f"Best Hyperparameters (GridSearchCV): `{det['best_params']}`")
                c_rep, c_cm = st.columns([1.2, 1])
                with c_rep:
                    st.markdown("**Classification Report**")
                    st.dataframe(det["report_df"], width="stretch")
                with c_cm:
                    cm = det["cm"]
                    labels_disp = [prepared.label_map.get(lbl, str(lbl)) for lbl in det["cm_labels"]]
                    fig_cm = px.imshow(
                        cm,
                        text_auto=True,
                        x=labels_disp,
                        y=labels_disp,
                        labels={"x": "Prediksi", "y": "Aktual"},
                        color_continuous_scale="Blues",
                        title=f"Confusion Matrix — {m_name}",
                    )
                    apply_academic_theme(fig_cm, height=360)
                    st.plotly_chart(fig_cm, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

    # --- 4. INTERPRETABILITY & FEATURE IMPORTANCE ---
    st.divider()
    st.markdown(f"#### 4. Faktor Paling Berpengaruh (Permutation Importance — {best_name})")
    perm_df = results["perm_importance"]
    if not perm_df.empty:
        top_plot = perm_df.head(15).sort_values("Importance Mean", ascending=True)
        fig_imp = px.bar(
            top_plot,
            x="Importance Mean",
            y="Fitur",
            error_x="Importance SD",
            orientation="h",
            color="Importance Mean",
            color_continuous_scale="Blues",
            title=f"Top Fitur Paling Berpengaruh ({best_name}, Test Set Permutation)",
        )
        apply_academic_theme(fig_imp, height=max(360, len(top_plot) * 28 + 110))
        st.plotly_chart(fig_imp, width="stretch", config=HIGH_RES_PLOTLY_CONFIG)

        c_top5, c_lr = st.columns(2)
        with c_top5:
            st.markdown("**Top 5 Prediktor Utama:**")
            for idx, row in perm_df.head(5).iterrows():
                st.write(f"**{idx + 1}. {row['Fitur']}** — Importance: `{row['Importance Mean']:.4f} (+/- {row['Importance SD']:.4f})`")
        with c_lr:
            if not results["lr_coefficients"].empty:
                with st.expander("Koefisien & Odds Ratio (Logistic Regression)", expanded=False):
                    st.dataframe(results["lr_coefficients"].head(15), width="stretch", hide_index=True)

    # --- 5. LIVE WHAT-IF PREDICTOR ---
    st.divider()
    st.markdown("#### 5. Simulasi Prediksi Interaktif (What-If Simulator)")
    st.caption(f"Uji model terbaik (`{best_name}`) secara langsung pada profil sampel baru berdasarkan skema dataset aktif.")

    with st.form(key=f"whatif_form_{prepared.dataset_key}"):
        X_sample = prepared.X_raw
        input_vals: dict[str, Any] = {}
        cols_ui = st.columns(3)
        for idx, col in enumerate(X_sample.columns):
            container = cols_ui[idx % 3]
            with container:
                if col in prepared.numeric_features:
                    s_num = pd.to_numeric(X_sample[col], errors="coerce").dropna()
                    med = float(s_num.median()) if not s_num.empty else 0.0
                    vmin = float(s_num.min()) if not s_num.empty else 0.0
                    vmax = float(s_num.max()) if not s_num.empty else 100.0
                    is_int_like = bool((s_num % 1 == 0).all()) if not s_num.empty else False
                    if is_int_like:
                        input_vals[col] = st.number_input(
                            col,
                            min_value=int(np.floor(vmin)),
                            max_value=int(np.ceil(vmax)),
                            value=int(round(med)),
                            step=1,
                            key=f"sim_{prepared.dataset_key}_{col}",
                        )
                    else:
                        input_vals[col] = st.number_input(
                            col,
                            min_value=float(vmin),
                            max_value=float(vmax),
                            value=round(med, 3),
                            key=f"sim_{prepared.dataset_key}_{col}",
                        )
                else:
                    opts = X_sample[col].dropna().astype(str).unique().tolist() or ["Unknown"]
                    mode_v = str(X_sample[col].dropna().astype(str).mode().iloc[0]) if not X_sample[col].dropna().empty else opts[0]
                    def_i = opts.index(mode_v) if mode_v in opts else 0
                    input_vals[col] = st.selectbox(col, opts, index=def_i, key=f"sim_{prepared.dataset_key}_{col}")

        submitted = st.form_submit_button("Prediksi Sampel Ini", type="primary")

    if submitted:
        input_df = pd.DataFrame([input_vals])
        pred_val = results["best_pipeline"].predict(input_df)[0]
        if is_cls:
            pred_label = prepared.label_map.get(pred_val, str(pred_val))
            msg = f"Hasil Prediksi ({best_name}): **{pred_label}**"
            if hasattr(results["best_pipeline"], "predict_proba"):
                probs = results["best_pipeline"].predict_proba(input_df)[0]
                classes = results["best_pipeline"].classes_
                prob_str = " | ".join(
                    f"{prepared.label_map.get(c, str(c))}: **{p:.1%}**" for c, p in zip(classes, probs)
                )
                msg += f"<br>{prob_str}"
            render_callout("Output Simulator Prediksi", msg, variant="info")
        else:
            render_callout(
                "Output Simulator Prediksi",
                f"Estimasi nilai `{prepared.target_col}` ({best_name}): <strong>{pred_val:.4f}</strong>",
                variant="info",
            )

    # --- 6. OPTIONAL COMPANION REGRESSION BENCHMARK ---
    if is_cls and prepared.target_col and prepared.target_col in prepared.raw_cleaned_df.columns:
        raw_target_series = prepared.raw_cleaned_df[prepared.target_col]
        is_target_num = pd.api.types.is_numeric_dtype(raw_target_series) and not pd.api.types.is_bool_dtype(raw_target_series)
        st.divider()
        with st.expander("6. Evaluasi Regresi Pendamping (Opsional untuk Target Numerik)", expanded=False):
            if is_target_num and raw_target_series.nunique(dropna=True) > 2:
                st.caption(
                    f"Target asli `{prepared.target_col}` bersifat numerik kontinu. Jika paper membutuhkan pembanding regresi "
                    "(R2, RMSE, MAE), aktifkan benchmark cepat di bawah ini."
                )
                if st.checkbox("Hitung Benchmark Regresi Pendamping (Ridge & Random Forest Regressor)", key=f"reg_comp_{prepared.dataset_key}"):
                    reg_bundle = PreparedPipelineData(
                        dataset_key=prepared.dataset_key,
                        dataset_name=prepared.dataset_name,
                        raw_cleaned_df=prepared.raw_cleaned_df,
                        X_raw=prepared.X_raw,
                        y=pd.to_numeric(raw_target_series, errors="coerce"),
                        task_type="Regression",
                        target_col=prepared.target_col,
                        target_description=f"{prepared.target_col} (Regresi Pendamping)",
                        label_map={},
                        numeric_features=prepared.numeric_features,
                        categorical_features=prepared.categorical_features,
                        dropped_cols=prepared.dropped_cols,
                        leakage_report=prepared.leakage_report,
                        encoding_method=prepared.encoding_method,
                        missing_strategy=prepared.missing_strategy,
                        remove_duplicates=prepared.remove_duplicates,
                        cluster_ready_df=prepared.cluster_ready_df,
                    )
                    reg_res = train_and_evaluate_suite(
                        prepared=reg_bundle,
                        algo_choices=["Ridge Regression", "Random Forest Regressor"],
                        test_size=test_size,
                        cv_folds=cv_folds,
                        scaler_choice=scaler_choice,
                        do_hyperparameter=False,
                        balanced_weights=False,
                    )
                    st.session_state["companion_regression"] = reg_res["leaderboard"]
                    st.dataframe(reg_res["leaderboard"], width="stretch", hide_index=True)
            else:
                st.session_state.pop("companion_regression", None)
                st.info(
                    f"Target `{prepared.target_col}` bertipe kategorikal/diskrit (bukan numerik kontinu), sehingga evaluasi regresi (R2/RMSE) "
                    "tidak diterapkan dan fokus evaluasi menggunakan metrik klasifikasi (Accuracy, Macro F1, ROC-AUC, Confusion Matrix)."
                )
