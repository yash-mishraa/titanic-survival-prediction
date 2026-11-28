"""Leakage-free, scikit-learn-compatible passenger feature transformers."""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TITLE_EQUIVALENTS = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}
CORE_TITLES = frozenset({"Mr", "Mrs", "Miss", "Master"})


def extract_raw_title(name: object) -> str:
    """Extract raw passenger title from a Kaggle Titanic Name string."""
    if pd.isna(name):
        return "Unknown"
    match = pd.Series([str(name)]).str.extract(r",\s*([^\.]+)\.", expand=False).iloc[0]
    if pd.isna(match) or not str(match).strip():
        return "Unknown"
    return str(match).strip()


def normalize_ticket_prefix(ticket: object) -> str:
    """Normalize a Ticket string into an alphanumeric prefix or NUMERIC/MISSING."""
    if pd.isna(ticket) or not str(ticket).strip():
        return "MISSING"
    cleaned = str(ticket).replace(".", "").replace("/", "").strip()
    tokens = cleaned.split()
    if len(tokens) <= 1:
        token = tokens[0] if tokens else ""
        return "NUMERIC" if token.isdigit() else (token.upper() or "NUMERIC")
    prefix_tokens = [tok.upper() for tok in tokens[:-1] if not tok.isdigit()]
    if not prefix_tokens:
        # Handle cases where non-digit prefix sits in tokens without trailing numeric
        alpha = [tok.upper() for tok in tokens if not tok.isdigit()]
        return "".join(alpha) if alpha else "NUMERIC"
    return "".join(prefix_tokens)


def normalize_ticket_value(ticket: object) -> Optional[str]:
    """Normalize a full Ticket identifier for exact group-frequency matching."""
    if pd.isna(ticket):
        return None
    text = " ".join(str(ticket).strip().upper().split())
    return text or None


class TitleExtractor(BaseEstimator, TransformerMixin):
    """Extract Title and grouped TitleGroup from Name without using target labels."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TitleExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "Name" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Name'.")
        df = X.copy()
        titles = df["Name"].apply(extract_raw_title)
        mapped = titles.replace(TITLE_EQUIVALENTS)
        df["Title"] = titles
        df["TitleGroup"] = mapped.where(mapped.isin(CORE_TITLES), "Rare")
        return df


class FamilyFeatureExtractor(BaseEstimator, TransformerMixin):
    """Derive FamilySize, IsAlone, and FamilySizeGroup from SibSp and Parch."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FamilyFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        for col in ("SibSp", "Parch"):
            if col not in X.columns:
                raise ValueError(f"Input DataFrame must contain '{col}'.")
        df = X.copy()
        sibsp = pd.to_numeric(df["SibSp"], errors="coerce").fillna(0)
        parch = pd.to_numeric(df["Parch"], errors="coerce").fillna(0)
        family_size = (sibsp + parch + 1).astype(int)
        df["FamilySize"] = family_size
        df["IsAlone"] = (family_size == 1).astype(int)
        df["FamilySizeGroup"] = np.select(
            [family_size == 1, family_size <= 4],
            ["Solo", "Small"],
            default="Large",
        )
        return df


class CabinFeatureExtractor(BaseEstimator, TransformerMixin):
    """Derive HasCabin indicator and CabinDeck letter without treating missing as a deck."""

    def __init__(self, missing_deck_label: str = "Missing") -> None:
        self.missing_deck_label = missing_deck_label

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CabinFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "Cabin" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Cabin'.")
        df = X.copy()
        has_cabin = df["Cabin"].notna() & (df["Cabin"].astype(str).str.strip() != "")
        df["HasCabin"] = has_cabin.astype(int)

        def _deck(val: object) -> str:
            if pd.isna(val):
                return self.missing_deck_label
            text = str(val).strip()
            if not text:
                return self.missing_deck_label
            for ch in text:
                if ch.isalpha():
                    return ch.upper()
            return self.missing_deck_label

        df["CabinDeck"] = df["Cabin"].apply(_deck)
        return df


class FareFeatureExtractor(BaseEstimator, TransformerMixin):
    """Create LogFare = log1p(Fare) safely while leaving invalid/missing entries as NaN."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FareFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "Fare" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Fare'.")
        df = X.copy()
        fare = pd.to_numeric(df["Fare"], errors="coerce")
        valid = fare.notna() & np.isfinite(fare) & (fare >= 0)
        log_fare = pd.Series(np.nan, index=df.index, dtype=float)
        log_fare.loc[valid] = np.log1p(fare.loc[valid])
        df["LogFare"] = log_fare
        return df


class FarePerPersonExtractor(BaseEstimator, TransformerMixin):
    """Derive row-local FarePerPerson = Fare / FamilySize safely without cross-row leakage."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FarePerPersonExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "Fare" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Fare'.")
        df = X.copy()
        if "FamilySize" in df.columns:
            denom = pd.to_numeric(df["FamilySize"], errors="coerce").fillna(1).clip(lower=1)
        else:
            for col in ("SibSp", "Parch"):
                if col not in df.columns:
                    raise ValueError(f"Input DataFrame must contain 'FamilySize' or '{col}'.")
            sibsp = pd.to_numeric(df["SibSp"], errors="coerce").fillna(0)
            parch = pd.to_numeric(df["Parch"], errors="coerce").fillna(0)
            denom = (sibsp + parch + 1).clip(lower=1)

        fare = pd.to_numeric(df["Fare"], errors="coerce")
        valid = fare.notna() & np.isfinite(fare) & (fare >= 0)
        fare_per_person = pd.Series(np.nan, index=df.index, dtype=float)
        fare_per_person.loc[valid] = fare.loc[valid] / denom.loc[valid]
        df["FarePerPerson"] = fare_per_person
        return df


class TicketPrefixExtractor(BaseEstimator, TransformerMixin):
    """Extract normalized TicketPrefix, collapsing prefixes below min_count learned on train."""

    def __init__(self, min_count: int = 5, rare_label: str = "RARE") -> None:
        self.min_count = min_count
        self.rare_label = rare_label

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TicketPrefixExtractor":
        if "Ticket" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Ticket'.")
        prefixes = X["Ticket"].apply(normalize_ticket_prefix)
        counts = prefixes.value_counts()
        self.frequent_prefixes_ = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "Ticket" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Ticket'.")
        if not hasattr(self, "frequent_prefixes_"):
            raise RuntimeError("TicketPrefixExtractor must be fitted before transform().")
        df = X.copy()
        prefixes = df["Ticket"].apply(normalize_ticket_prefix)
        df["TicketPrefix"] = prefixes.where(prefixes.isin(self.frequent_prefixes_), self.rare_label)
        return df


class TicketGroupSizeTransformer(BaseEstimator, TransformerMixin):
    """Learn training-fold Ticket frequencies; map unseen/missing tickets to unseen_value."""

    def __init__(self, unseen_value: int = 1) -> None:
        self.unseen_value = unseen_value

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TicketGroupSizeTransformer":
        if "Ticket" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Ticket'.")
        normalized = X["Ticket"].apply(normalize_ticket_value).dropna()
        self.ticket_counts_ = normalized.value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if "Ticket" not in X.columns:
            raise ValueError("Input DataFrame must contain 'Ticket'.")
        if not hasattr(self, "ticket_counts_"):
            raise RuntimeError("TicketGroupSizeTransformer must be fitted before transform().")
        df = X.copy()
        normalized = df["Ticket"].apply(normalize_ticket_value)
        df["TicketGroupSize"] = normalized.map(
            lambda tok: self.ticket_counts_.get(tok, self.unseen_value) if tok is not None else self.unseen_value
        ).astype(int)
        return df


class ConditionalAgeImputer(BaseEstimator, TransformerMixin):
    """Impute missing Age strictly from training medians via TitleGroup/Pclass hierarchy."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ConditionalAgeImputer":
        for col in ("Age", "TitleGroup", "Pclass"):
            if col not in X.columns:
                raise ValueError(f"Input DataFrame must contain '{col}' before ConditionalAgeImputer.")

        age = pd.to_numeric(X["Age"], errors="coerce")
        observed = X.loc[age.notna(), ["TitleGroup", "Pclass"]].copy()
        observed["Age"] = age.loc[age.notna()]

        if observed.empty:
            raise ValueError("Cannot fit ConditionalAgeImputer without any observed Age values.")

        self.group_medians_ = (
            observed.groupby(["TitleGroup", "Pclass"], observed=True)["Age"].median().to_dict()
        )
        self.title_medians_ = observed.groupby("TitleGroup", observed=True)["Age"].median().to_dict()
        self.pclass_medians_ = observed.groupby("Pclass", observed=True)["Age"].median().to_dict()
        self.global_median_ = float(observed["Age"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        for col in ("Age", "TitleGroup", "Pclass"):
            if col not in X.columns:
                raise ValueError(f"Input DataFrame must contain '{col}' before ConditionalAgeImputer.")
        if not hasattr(self, "global_median_"):
            raise RuntimeError("ConditionalAgeImputer must be fitted before transform().")

        df = X.copy()
        age = pd.to_numeric(df["Age"], errors="coerce")
        missing_mask = age.isna()

        if missing_mask.any():
            imputed_values = []
            for title_grp, pclass in zip(
                df.loc[missing_mask, "TitleGroup"],
                df.loc[missing_mask, "Pclass"],
            ):
                if (title_grp, pclass) in self.group_medians_:
                    val = self.group_medians_[(title_grp, pclass)]
                elif title_grp in self.title_medians_:
                    val = self.title_medians_[title_grp]
                elif pclass in self.pclass_medians_:
                    val = self.pclass_medians_[pclass]
                else:
                    val = self.global_median_
                imputed_values.append(float(val))
            age.loc[missing_mask] = imputed_values

        df["Age"] = age
        return df
