"""Dynamic dataset discovery, universal tabular loading, persistence, and schema profiling."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_CUSTOM_DIR = DATA_DIR / "custom"
DATASETS_DIR = DATA_CUSTOM_DIR
CATALOG_PATH = DATA_CUSTOM_DIR / "catalog.json"

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json"}
ID_NAME_PATTERN = re.compile(
    r"^(id|.*_id|id_.*|nim|nis|nisn|nrp|npm|uuid|guid|kode|code|index|no|row_id|nama|name|full_name)$",
    re.IGNORECASE,
)
TARGET_PRIORITY_NAMES = [
    "g3",
    "math score",
    "stress_level",
    "target",
    "label",
    "outcome",
    "status",
    "class",
    "grade",
    "final_grade",
    "gpa",
    "ipk",
    "score",
    "pass",
    "lulus",
    "kelulusan",
    "y",
]


@dataclass
class DatasetEntry:
    """Metadata describing an available dataset in the dynamic registry."""

    dataset_id: str
    name: str
    kind: str  # "raw" | "saved" | "file" | "builtin"
    source: str
    description: str
    path: Path | None = None
    default_target: str | None = None
    created_at: str | None = None
    file_hash: str | None = None
    source_url: str = ""
    editable_hint: str = ""


@dataclass
class DatasetProfile:
    """Inferred schema and quality profile for any loaded DataFrame."""

    n_rows: int
    n_cols: int
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    boolean_cols: list[str] = field(default_factory=list)
    datetime_cols: list[str] = field(default_factory=list)
    id_cols: list[str] = field(default_factory=list)
    constant_cols: list[str] = field(default_factory=list)
    high_cardinality_cols: list[str] = field(default_factory=list)
    duplicate_rows: int = 0
    missing_cells: int = 0
    missing_pct: float = 0.0
    col_metadata: pd.DataFrame = field(default_factory=pd.DataFrame)


def ensure_datasets_dir() -> Path:
    """Ensure the persistent datasets directory exists."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return DATASETS_DIR


def load_catalog() -> dict[str, dict[str, Any]]:
    """Read custom dataset metadata from datasets/catalog.json."""
    if not CATALOG_PATH.exists():
        return {}
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_catalog(catalog: dict[str, dict[str, Any]]) -> None:
    """Persist custom dataset metadata to datasets/catalog.json."""
    ensure_datasets_dir()
    CATALOG_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return slug or f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names, remove fully blank artifact columns, and reset index."""
    cleaned = df.copy()

    # Drop completely empty Unnamed index columns if they carry no info
    unnamed_empty = [
        c for c in cleaned.columns
        if str(c).startswith("Unnamed:") and cleaned[c].dropna().empty
    ]
    if unnamed_empty:
        cleaned = cleaned.drop(columns=unnamed_empty)

    # Deduplicate and normalize column names
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for i, col in enumerate(cleaned.columns):
        base = str(col).strip() or f"col_{i}"
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 1
            new_cols.append(base)
    cleaned.columns = new_cols

    # Drop rows that are entirely NaN
    cleaned = cleaned.dropna(how="all").reset_index(drop=True)
    return cleaned


def _decode_and_read_delimited(raw_bytes: bytes, preferred_sep: str | None = None) -> pd.DataFrame:
    """Read CSV/TSV bytes robustly across encodings and delimiters."""
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    last_error: Exception | None = None

    for enc in encodings:
        try:
            text = raw_bytes.decode(enc)
        except UnicodeDecodeError as err:
            last_error = err
            continue

        sample = "\n".join(text.splitlines()[:20])
        sep = preferred_sep
        if sep is None:
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                sep = dialect.delimiter
            except csv.Error:
                sep = ","

        try:
            df = pd.read_csv(io.StringIO(text), sep=sep)
            # If single-column parse happened with wrong separator, retry common alternatives
            if df.shape[1] == 1 and preferred_sep is None:
                for alt_sep in [";", "\t", "|", ","]:
                    if alt_sep == sep:
                        continue
                    alt_df = pd.read_csv(io.StringIO(text), sep=alt_sep)
                    if alt_df.shape[1] > 1:
                        df = alt_df
                        break
            return _sanitize_dataframe(df)
        except Exception as err:
            last_error = err

    raise ValueError(f"Gagal membaca file teks tabular: {last_error}")


def get_excel_sheet_names(raw_bytes: bytes, filename: str) -> list[str]:
    """Return available Excel sheet names, or empty list if file is non-Excel/CSV-disguised."""
    ext = Path(filename).suffix.lower()
    if ext not in {".xlsx", ".xls"}:
        return []
    try:
        excel = pd.ExcelFile(io.BytesIO(raw_bytes), engine="openpyxl" if ext == ".xlsx" else None)
        return list(excel.sheet_names)
    except Exception:
        return []


def read_tabular_bytes(
    raw_bytes: bytes,
    filename: str,
    sheet_name: str | int | None = 0,
) -> pd.DataFrame:
    """Read any supported tabular dataset from raw bytes with graceful fallbacks."""
    ext = Path(filename).suffix.lower()

    if ext == ".csv":
        return _decode_and_read_delimited(raw_bytes)
    if ext == ".tsv":
        return _decode_and_read_delimited(raw_bytes, preferred_sep="\t")
    if ext == ".parquet":
        return _sanitize_dataframe(pd.read_parquet(io.BytesIO(raw_bytes)))
    if ext == ".json":
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        try:
            return _sanitize_dataframe(pd.read_json(io.StringIO(text)))
        except ValueError:
            return _sanitize_dataframe(pd.read_json(io.StringIO(text), lines=True))
    if ext == ".xlsx":
        df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=sheet_name or 0, engine="openpyxl")
        return _sanitize_dataframe(df)
    if ext == ".xls":
        # Try genuine legacy Excel first; if xlrd unavailable or file is disguised CSV/HTML, fallback
        try:
            df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=sheet_name or 0)
            return _sanitize_dataframe(df)
        except Exception:
            text_head = raw_bytes[:1024].decode("utf-8", errors="ignore").lower()
            if "<table" in text_head or "<html" in text_head:
                tables = pd.read_html(io.BytesIO(raw_bytes))
                if tables:
                    return _sanitize_dataframe(tables[0])
            return _decode_and_read_delimited(raw_bytes)

    raise ValueError(f"Format file `{ext}` belum didukung. Gunakan CSV, TSV, XLSX, XLS, Parquet, atau JSON.")


def read_tabular_path(path: Path, sheet_name: str | int | None = 0) -> pd.DataFrame:
    """Read a tabular dataset file from disk."""
    return read_tabular_bytes(path.read_bytes(), path.name, sheet_name=sheet_name)


@st.cache_data(show_spinner=False)
def generate_student_alcohol_dataset(n: int = 395) -> pd.DataFrame:
    """Simulated Student Alcohol Consumption dataset (UCI ML Repository benchmark)."""
    rng = np.random.default_rng(42)
    data: dict[str, Any] = {
        "school": rng.choice(["GP", "MS"], n, p=[0.65, 0.35]),
        "sex": rng.choice(["F", "M"], n, p=[0.53, 0.47]),
        "age": rng.choice([15, 16, 17, 18, 19, 20, 21, 22], n, p=[0.16, 0.24, 0.22, 0.20, 0.10, 0.05, 0.02, 0.01]),
        "address": rng.choice(["U", "R"], n, p=[0.78, 0.22]),
        "famsize": rng.choice(["GT3", "LE3"], n, p=[0.68, 0.32]),
        "Pstatus": rng.choice(["T", "A"], n, p=[0.83, 0.17]),
        "Medu": rng.choice([0, 1, 2, 3, 4], n, p=[0.01, 0.15, 0.25, 0.30, 0.29]),
        "Fedu": rng.choice([0, 1, 2, 3, 4], n, p=[0.02, 0.22, 0.28, 0.25, 0.23]),
        "traveltime": rng.choice([1, 2, 3, 4], n, p=[0.55, 0.30, 0.10, 0.05]),
        "studytime": rng.choice([1, 2, 3, 4], n, p=[0.25, 0.45, 0.20, 0.10]),
        "failures": rng.choice([0, 1, 2, 3], n, p=[0.65, 0.20, 0.10, 0.05]),
        "schoolsup": rng.choice(["yes", "no"], n, p=[0.12, 0.88]),
        "famsup": rng.choice(["yes", "no"], n, p=[0.60, 0.40]),
        "paid": rng.choice(["yes", "no"], n, p=[0.46, 0.54]),
        "activities": rng.choice(["yes", "no"], n, p=[0.51, 0.49]),
        "higher": rng.choice(["yes", "no"], n, p=[0.90, 0.10]),
        "internet": rng.choice(["yes", "no"], n, p=[0.66, 0.34]),
        "romantic": rng.choice(["yes", "no"], n, p=[0.33, 0.67]),
        "famrel": rng.choice([1, 2, 3, 4, 5], n, p=[0.03, 0.05, 0.17, 0.50, 0.25]),
        "freetime": rng.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.12, 0.40, 0.30, 0.13]),
        "goout": rng.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.20, 0.35, 0.25, 0.15]),
        "Dalc": rng.choice([1, 2, 3, 4, 5], n, p=[0.60, 0.20, 0.10, 0.06, 0.04]),
        "Walc": rng.choice([1, 2, 3, 4, 5], n, p=[0.35, 0.25, 0.20, 0.12, 0.08]),
        "health": rng.choice([1, 2, 3, 4, 5], n, p=[0.10, 0.10, 0.25, 0.20, 0.35]),
        "absences": np.clip(rng.exponential(5, n).astype(int), 0, 75),
    }
    base = (
        5
        + data["Medu"] * 0.8
        + data["studytime"] * 1.2
        - data["failures"] * 2.5
        - data["Dalc"] * 0.7
        - data["Walc"] * 0.4
    )
    noise1 = rng.normal(0, 2.5, n)
    data["G1"] = np.clip((base + noise1 + rng.normal(0, 1.5, n)).astype(int), 0, 20)
    data["G2"] = np.clip((base + noise1 * 0.8 + rng.normal(0, 1.5, n)).astype(int), 0, 20)
    data["G3"] = np.clip((base + noise1 * 0.6 + rng.normal(0, 2.0, n)).astype(int), 0, 20)
    return pd.DataFrame(data)


@st.cache_data(show_spinner=False)
def generate_student_stress_dataset(n: int = 500) -> pd.DataFrame:
    """Simulated Student Stress Factors dataset (Kaggle benchmark)."""
    rng = np.random.default_rng(123)
    data: dict[str, Any] = {
        "anxiety_level": rng.integers(0, 22, n),
        "self_esteem": rng.integers(0, 31, n),
        "mental_health_history": rng.choice([0, 1], n, p=[0.65, 0.35]),
        "depression": rng.integers(0, 28, n),
        "headache": rng.integers(0, 6, n),
        "blood_pressure": rng.integers(1, 4, n),
        "sleep_quality": rng.integers(0, 6, n),
        "breathing_problem": rng.integers(0, 6, n),
        "noise_level": rng.integers(0, 6, n),
        "living_conditions": rng.integers(0, 6, n),
        "safety": rng.integers(0, 6, n),
        "basic_needs": rng.integers(0, 6, n),
        "academic_performance": rng.integers(0, 6, n),
        "study_load": rng.integers(0, 6, n),
        "teacher_student_relationship": rng.integers(0, 6, n),
        "future_career_concerns": rng.integers(0, 6, n),
        "social_support": rng.integers(0, 4, n),
        "peer_pressure": rng.integers(0, 6, n),
        "extracurricular_activities": rng.integers(0, 6, n),
        "bullying": rng.integers(0, 6, n),
    }
    stress_raw = (
        data["anxiety_level"] * 0.3
        + data["depression"] * 0.25
        + data["study_load"] * 1.2
        + data["peer_pressure"] * 0.8
        - data["self_esteem"] * 0.15
        - data["social_support"] * 0.5
        + data["sleep_quality"] * 0.4
        + rng.normal(0, 2.0, n)
    )
    stress_norm = (stress_raw - stress_raw.min()) / max(stress_raw.max() - stress_raw.min(), 1e-9)
    data["stress_level"] = pd.cut(stress_norm, bins=3, labels=["Low", "Medium", "High"]).astype(str)
    return pd.DataFrame(data)


def discover_datasets() -> list[DatasetEntry]:
    """Discover datasets across data/raw/, data/custom/, root, and built-in benchmarks."""
    catalog = load_catalog()
    entries: list[DatasetEntry] = []
    seen_hashes: set[str] = set()
    ext_priority = {".csv": 0, ".xlsx": 1, ".parquet": 2, ".tsv": 3, ".json": 4, ".xls": 5}
    ignored_names = {"catalog.json", "narratives.json", "package.json", "package-lock.json", "tsconfig.json"}

    # 1. Core canonical datasets in data/raw/ (Read-only / primary datasets for paper reproducibility)
    if DATA_RAW_DIR.exists():
        raw_files = sorted(
            [
                p
                for p in DATA_RAW_DIR.iterdir()
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and p.name.lower() not in ignored_names
                and not p.name.startswith(".")
            ],
            key=lambda p: (ext_priority.get(p.suffix.lower(), 99), p.name.lower()),
        )
        for path in raw_files:
            fhash = _file_sha256(path)
            if fhash in seen_hashes:
                continue
            seen_hashes.add(fhash)
            is_students = path.stem.lower() == "studentsperformance"
            entries.append(
                DatasetEntry(
                    dataset_id=f"raw::{path.name}",
                    name="Students Performance in Exams (Kaggle)" if is_students else path.stem,
                    kind="raw",
                    source="Kaggle (spscientist / R. Kimmons)" if is_students else f"data/raw ({path.name})",
                    description=(
                        "Dataset utama Kaggle (72.04 kB, 1.000 baris x 8 kolom, 100% valid & 0% missing)."
                        if is_students
                        else f"Dataset utama tetap di data/raw/{path.name}"
                    ),
                    path=path,
                    default_target="math score" if is_students else None,
                    file_hash=fhash,
                    source_url=(
                        "https://www.kaggle.com/datasets/spscientist/students-performance-in-exams"
                        if is_students
                        else ""
                    ),
                    editable_hint="Tetap (Dataset Utama / Read-Only)",
                )
            )

    # 2. Custom / uploaded / merged datasets in data/custom/
    if DATA_CUSTOM_DIR.exists():
        saved_files = sorted(
            [
                p
                for p in DATA_CUSTOM_DIR.iterdir()
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and p.name.lower() not in ignored_names
                and not p.name.startswith(".")
            ],
            key=lambda p: p.name.lower(),
        )
        for path in saved_files:
            fhash = _file_sha256(path)
            if fhash in seen_hashes:
                continue
            seen_hashes.add(fhash)
            meta = catalog.get(path.name, {})
            entries.append(
                DatasetEntry(
                    dataset_id=f"saved::{path.name}",
                    name=meta.get("name", path.stem.replace("_", " ").title()),
                    kind="saved",
                    source=meta.get("source", "Koleksi Custom (data/custom)"),
                    description=meta.get("description", f"Dataset tambahan tersimpan ({path.name})"),
                    path=path,
                    default_target=meta.get("default_target"),
                    created_at=meta.get("created_at"),
                    file_hash=fhash,
                    source_url=meta.get("source_url", ""),
                    editable_hint="Dinamis (Boleh Ditambah / Edit / Hapus)",
                )
            )

    # 3. Any extra data files dropped directly in workspace root
    root_files = sorted(
        [
            p
            for p in BASE_DIR.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and p.name.lower() not in ignored_names
            and not p.name.startswith(".")
        ],
        key=lambda p: (ext_priority.get(p.suffix.lower(), 99), p.name.lower()),
    )
    for path in root_files:
        fhash = _file_sha256(path)
        if fhash in seen_hashes:
            continue
        seen_hashes.add(fhash)
        is_students = path.stem.lower() == "studentsperformance"
        entries.append(
            DatasetEntry(
                dataset_id=f"file::{path.name}",
                name="Students Performance in Exams (Kaggle)" if is_students else path.stem,
                kind="file",
                source="Kaggle (Local File)" if is_students else f"Workspace ({path.name})",
                description=(
                    "Data nilai ujian (Math, Reading, Writing) dan latar belakang siswa."
                    if is_students
                    else f"File data lokal otomatis terdeteksi: {path.name}"
                ),
                path=path,
                default_target="math score" if is_students else None,
                file_hash=fhash,
                source_url=(
                    "https://www.kaggle.com/datasets/spscientist/students-performance-in-exams"
                    if is_students
                    else ""
                ),
                editable_hint="File Lokal (Sebaiknya pindah ke data/custom)",
            )
        )

    # 4. Built-in simulated benchmarks (always available)
    entries.extend(
        [
            DatasetEntry(
                dataset_id="builtin::alcohol",
                name="Student Alcohol Consumption (UCI - Simulated)",
                kind="builtin",
                source="UCI ML Repository (Simulated)",
                description="Simulasi 395 siswa dengan faktor demografis, kebiasaan belajar, konsumsi alkohol, dan nilai G1-G3 (Cortez & Silva, 2008).",
                default_target="G3",
                source_url="https://archive.ics.uci.edu/dataset/320/student+performance",
                editable_hint="Built-in Benchmark (Simulasi)",
            ),
            DatasetEntry(
                dataset_id="builtin::stress",
                name="Student Stress Factors (Kaggle - Simulated)",
                kind="builtin",
                source="Kaggle (Simulated)",
                description="Simulasi 500 siswa dengan 20 faktor psikologis, akademik, lingkungan, serta kategori stress_level.",
                default_target="stress_level",
                source_url="https://www.kaggle.com/datasets",
                editable_hint="Built-in Benchmark (Simulasi)",
            ),
        ]
    )

    return entries


def load_entry_dataframe(entry: DatasetEntry, sheet_name: str | int | None = 0) -> pd.DataFrame:
    """Load a DataFrame from a DatasetEntry."""
    if entry.dataset_id == "builtin::alcohol":
        return generate_student_alcohol_dataset()
    if entry.dataset_id == "builtin::stress":
        return generate_student_stress_dataset()
    if entry.path is not None and entry.path.exists():
        return read_tabular_path(entry.path, sheet_name=sheet_name)
    raise FileNotFoundError(f"Sumber dataset `{entry.name}` tidak ditemukan.")


def save_dataset_to_collection(
    df: pd.DataFrame,
    display_name: str,
    source: str = "User Upload",
    description: str = "",
    default_target: str | None = None,
    source_url: str = "",
) -> DatasetEntry:
    """Save an uploaded or merged DataFrame to data/custom/ so it persists for future runs."""
    ensure_datasets_dir()
    slug = _slugify(display_name)
    filename = f"{slug}.csv"
    target_path = DATASETS_DIR / filename

    # Avoid accidentally overwriting different saved datasets with same slug
    counter = 2
    while target_path.exists():
        existing_hash = _file_sha256(target_path)
        new_bytes = df.to_csv(index=False).encode("utf-8-sig")
        new_hash = hashlib.sha256(new_bytes).hexdigest()
        if existing_hash == new_hash:
            break
        filename = f"{slug}_{counter}.csv"
        target_path = DATASETS_DIR / filename
        counter += 1

    df.to_csv(target_path, index=False, encoding="utf-8-sig")

    catalog = load_catalog()
    catalog[filename] = {
        "name": display_name.strip() or slug,
        "source": source.strip() or "User Upload",
        "description": description.strip() or f"Dataset diunggah pada {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "default_target": default_target,
        "source_url": source_url.strip(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_catalog(catalog)

    return DatasetEntry(
        dataset_id=f"saved::{filename}",
        name=catalog[filename]["name"],
        kind="saved",
        source=catalog[filename]["source"],
        description=catalog[filename]["description"],
        path=target_path,
        default_target=default_target,
        created_at=catalog[filename]["created_at"],
        file_hash=_file_sha256(target_path),
        source_url=catalog[filename]["source_url"],
        editable_hint="Dinamis (Boleh Ditambah / Edit / Hapus)",
    )


def delete_saved_dataset(dataset_id: str) -> bool:
    """Delete a user-saved dataset from datasets/ and catalog.json."""
    if not dataset_id.startswith("saved::"):
        return False
    filename = dataset_id.split("saved::", 1)[1]
    target_path = DATASETS_DIR / filename
    removed = False
    if target_path.exists() and target_path.is_file():
        target_path.unlink()
        removed = True

    catalog = load_catalog()
    if filename in catalog:
        catalog.pop(filename, None)
        save_catalog(catalog)
        removed = True
    return removed


def _is_datetime_series(series: pd.Series) -> bool:
    """Safely check whether a series is datetime or contains parseable date strings."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).head(30)
    if sample.empty:
        return False
    # Require obvious date separators so normal strings/numbers aren't misclassified
    if not sample.str.contains(r"[-/:T]", regex=True).mean() > 0.7:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return parsed.notna().mean() >= 0.8
    except Exception:
        return False


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Infer column roles, quality issues, and per-column statistics without pandas warnings."""
    n_rows, n_cols = df.shape
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    boolean_cols: list[str] = []
    datetime_cols: list[str] = []
    id_cols: list[str] = []
    constant_cols: list[str] = []
    high_cardinality_cols: list[str] = []
    meta_rows: list[dict[str, Any]] = []

    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        miss_pct = round(n_missing / max(n_rows, 1) * 100, 2)
        n_unique = int(s.nunique(dropna=True))

        if n_unique <= 1:
            role = "Constant"
            constant_cols.append(col)
        elif pd.api.types.is_bool_dtype(s):
            role = "Boolean"
            boolean_cols.append(col)
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            if ID_NAME_PATTERN.match(col) and n_unique >= max(10, int(0.8 * max(n_rows - n_missing, 1))):
                role = "ID-Like"
                id_cols.append(col)
            else:
                role = "Numeric"
                numeric_cols.append(col)
        elif _is_datetime_series(s):
            role = "Datetime"
            datetime_cols.append(col)
        else:
            non_null = max(n_rows - n_missing, 1)
            if (ID_NAME_PATTERN.match(col) and n_unique >= max(10, int(0.75 * non_null))) or (
                n_rows >= 25 and n_unique == non_null
            ):
                role = "ID-Like"
                id_cols.append(col)
            else:
                role = "Categorical"
                categorical_cols.append(col)
                if n_unique > 30:
                    high_cardinality_cols.append(col)

        sample_vals = ", ".join(map(str, s.dropna().head(3).tolist()))
        meta_rows.append(
            {
                "Kolom": col,
                "Tipe Pandas": str(s.dtype),
                "Peran Terdeteksi": role,
                "Unique": n_unique,
                "Missing": n_missing,
                "Missing (%)": miss_pct,
                "Contoh Nilai": sample_vals[:60],
            }
        )

    total_cells = max(n_rows * n_cols, 1)
    missing_cells = int(df.isna().sum().sum())

    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        boolean_cols=boolean_cols,
        datetime_cols=datetime_cols,
        id_cols=id_cols,
        constant_cols=constant_cols,
        high_cardinality_cols=high_cardinality_cols,
        duplicate_rows=int(df.duplicated().sum()),
        missing_cells=missing_cells,
        missing_pct=round(missing_cells / total_cells * 100, 2),
        col_metadata=pd.DataFrame(meta_rows),
    )


def suggest_target_config(
    df: pd.DataFrame,
    profile: DatasetProfile,
    saved_default_target: str | None = None,
) -> dict[str, Any]:
    """Recommend target column, task type, and dynamic threshold for any dataset."""
    usable_cols = [
        c for c in df.columns if c not in set(profile.id_cols) | set(profile.constant_cols) | set(profile.datetime_cols)
    ]
    if not usable_cols:
        usable_cols = list(df.columns)

    chosen_target: str | None = None
    if saved_default_target and saved_default_target in usable_cols:
        chosen_target = saved_default_target
    else:
        lower_map = {c.lower(): c for c in usable_cols}
        for candidate in TARGET_PRIORITY_NAMES:
            if candidate in lower_map:
                chosen_target = lower_map[candidate]
                break
        if chosen_target is None and usable_cols:
            chosen_target = usable_cols[-1]

    if chosen_target is None:
        return {
            "target_col": None,
            "task_type": "Unsupervised Only",
            "threshold": 0.0,
            "positive_class": None,
        }

    s = df[chosen_target].dropna()
    is_num = chosen_target in profile.numeric_cols

    if is_num and not s.empty:
        vmin, vmax = float(s.min()), float(s.max())
        n_uniq = int(s.nunique())
        if n_uniq == 2:
            threshold = float(sorted(s.unique())[1])
            task_type = "Binary Classification"
        elif 0.0 <= vmin and vmax <= 20.0 and vmax > 5.0:
            threshold = 10.0
            task_type = "Binary Classification"
        elif 0.0 <= vmin and vmax <= 100.0 and vmax > 20.0:
            threshold = 60.0
            task_type = "Binary Classification"
        elif 0.0 <= vmin and vmax <= 4.5 and vmax > 1.5:
            threshold = 3.0
            task_type = "Binary Classification"
        else:
            threshold = round(float(s.median()), 2)
            task_type = "Binary Classification"
        return {
            "target_col": chosen_target,
            "task_type": task_type,
            "threshold": threshold,
            "positive_class": None,
        }

    # Categorical target
    counts = s.astype(str).value_counts()
    n_uniq = len(counts)
    pos_class = counts.index[0] if not counts.empty else None
    for preferred in ["high", "yes", "1", "true", "pass", "lulus", "positive", "completed"]:
        for val in counts.index:
            if str(val).strip().lower() == preferred:
                pos_class = val
                break

    task_type = "Binary Classification" if n_uniq == 2 else "Multi-Class Classification"
    if n_uniq > 12:
        task_type = "Binary Classification"

    return {
        "target_col": chosen_target,
        "task_type": task_type,
        "threshold": 0.0,
        "positive_class": pos_class,
    }
