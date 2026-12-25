"""Okunan OCR metnini data/ilac_listesi.csv ile bulanık eşleştiren modül."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rapidfuzz import fuzz, process


REQUIRED_COLUMNS = ["ilac_adi", "etkin_madde", "dozaj", "form", "kisa_not"]


@dataclass
class MatchResult:
    """En iyi ilaç eşleşme sonucu."""

    ilac_adi: str
    etkin_madde: str
    dozaj: str
    form: str
    kisa_not: str
    score: float

    def to_speech_text(self) -> str:
        """Görme engelli kullanıcı için doğal Türkçe sesli okuma metni üretir."""
        parts = [f"İlaç adı: {self.ilac_adi}."]
        if self.dozaj:
            parts.append(f"Dozaj: {self.dozaj}.")
        if self.form:
            parts.append(f"Form: {self.form}.")
        if self.etkin_madde:
            parts.append(f"Etkin madde: {self.etkin_madde}.")
        if self.kisa_not:
            parts.append(self.kisa_not)
        return " ".join(parts)


class MedicineMatcher:
    """CSV tabanlı ilaç listesinde bulanık (fuzzy) arama yapar."""

    def __init__(self, csv_path: str | Path = "data/ilac_listesi.csv"):
        self.csv_path = Path(csv_path)
        self.df = self._load_csv()

    def _load_csv(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            return pd.DataFrame(columns=REQUIRED_COLUMNS)
        df = pd.read_csv(self.csv_path).fillna("")
        for col in REQUIRED_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df

    @property
    def medicine_names(self) -> List[str]:
        return self.df["ilac_adi"].astype(str).tolist()

    def match(self, ocr_text: str, min_score: float = 55.0) -> Optional[MatchResult]:
        """OCR metnindeki en olası ilacı döndürür; eşik altındaysa None."""
        if self.df.empty or not ocr_text.strip():
            return None

        query = ocr_text.lower()
        choices = [name.lower() for name in self.medicine_names]

        best = process.extractOne(
            query,
            choices,
            scorer=fuzz.partial_ratio,
            score_cutoff=min_score,
        )
        if best is None:
            return None

        _, score, idx = best
        row = self.df.iloc[int(idx)]
        return MatchResult(
            ilac_adi=str(row["ilac_adi"]),
            etkin_madde=str(row["etkin_madde"]),
            dozaj=str(row["dozaj"]),
            form=str(row["form"]),
            kisa_not=str(row["kisa_not"]),
            score=float(score),
        )
