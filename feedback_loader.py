import os
from typing import List, Optional, Union
import pandas as pd
from utils import EmptyInputError, InvalidFileError, validate_feedback_text, logger

SUPPORTED_EXTENSIONS = {".txt", ".csv", ".xlsx", ".xls"}

def load_from_text(raw_text: str) -> List[str]:
    if raw_text is None or not raw_text.strip():
        raise EmptyInputError("No feedback text was entered.")
    blocks = [b.strip() for b in raw_text.split("\n\n") if b.strip()]
    if len(blocks) <= 1:
        blocks = [line.strip() for line in raw_text.split("\n") if line.strip()]
    entries = [validate_feedback_text(b) for b in blocks]
    if not entries:
        raise EmptyInputError("No usable feedback found in the provided text.")
    return entries

def load_from_file(file_path: str, text_column: Optional[str] = None) -> List[str]:
    if not file_path or not os.path.exists(file_path):
        raise InvalidFileError(f"File not found: {file_path}")
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidFileError(
            f"Unsupported file type '{ext}'. Supported types: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    try:
        if ext == ".txt":
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            return load_from_text(raw)
        if ext == ".csv":
            df = pd.read_csv(file_path)
        else:  # .xlsx / .xls
            df = pd.read_excel(file_path)
        return _extract_column(df, text_column)
    except (EmptyInputError, InvalidFileError):
        raise
    except Exception as exc:
        raise InvalidFileError(f"Could not read file '{file_path}': {exc}") from exc

def load_from_uploaded_dataframe(df: pd.DataFrame, text_column: Optional[str] = None) -> List[str]:
    return _extract_column(df, text_column)

def _extract_column(df: pd.DataFrame, text_column: Optional[str]) -> List[str]:
    if df is None or df.empty:
        raise EmptyInputError("The uploaded file is empty.")
    candidate_names = ["feedback", "review", "text", "comment", "message", "content"]
    if text_column and text_column in df.columns:
        col = text_column
    else:
        col = next(
            (c for c in df.columns if str(c).strip().lower() in candidate_names),
            df.columns[0],
        )
        logger.info("No explicit text_column given; using column '%s'", col)
    values = df[col].dropna().astype(str).tolist()
    entries = []
    for v in values:
        v = v.strip()
        if v:
            entries.append(v)
    if not entries:
        raise EmptyInputError(f"No usable feedback found in column '{col}'.")
    return entries

def load_feedback(source: Union[str, None], is_file: bool = False, text_column: Optional[str] = None) -> List[str]:
    if is_file:
        return load_from_file(source, text_column=text_column)
    return load_from_text(source)