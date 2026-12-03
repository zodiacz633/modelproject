"""학습, 평가, 입력 검증, 예측을 담당하는 모듈."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = [
    "제품유형",
    "대기온도_K",
    "공정온도_K",
    "회전속도_rpm",
    "토크_Nm",
    "공구사용시간_min",
]
NUMERIC_COLUMNS = FEATURE_COLUMNS[1:]
TARGET_COLUMN = "고장여부"
ID_COLUMN = "사례ID"
PRODUCT_TYPES = ["L", "M", "H"]


class DataValidationError(ValueError):
    """사용자 데이터에 필요한 열이나 올바른 값이 없을 때 발생한다."""


@dataclass
class TrainedModel:
    pipeline: Pipeline
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    confusion: pd.DataFrame
    train_ranges: dict[str, tuple[float, float]]
    defaults: dict[str, float]
    train_counts: dict[int, int]
    evaluation_counts: dict[int, int]


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """UTF-8 BOM 여부와 관계없이 CSV 바이트를 읽는다."""
    return pd.read_csv(BytesIO(content), encoding="utf-8-sig")


def _row_numbers(mask: pd.Series) -> str:
    positions = np.flatnonzero(mask.to_numpy())[:10]
    rows = ", ".join(str(int(position) + 2) for position in positions)
    remaining = int(mask.sum()) - len(positions)
    if remaining:
        rows += f" 외 {remaining}행"
    return rows


def _validated_features(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise DataValidationError("입력 자료를 표 형식으로 읽지 못했습니다.")

    missing_columns = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise DataValidationError(
            "필수 입력 열이 없습니다: " + ", ".join(missing_columns)
        )

    source = frame.loc[:, FEATURE_COLUMNS]
    features = pd.DataFrame(index=source.index)
    issues: list[str] = []

    product = source["제품유형"].astype("string").str.strip()
    empty_product = source["제품유형"].isna() | product.eq("")
    invalid_product = ~empty_product & ~product.isin(PRODUCT_TYPES)
    if empty_product.any():
        issues.append(f"제품유형 빈값 (행 {_row_numbers(empty_product)})")
    if invalid_product.any():
        invalid_values = sorted(product[invalid_product].dropna().unique().tolist())
        issues.append(
            f"제품유형은 L/M/H만 허용됩니다 (행 {_row_numbers(invalid_product)}, "
            f"입력값: {', '.join(invalid_values[:5])})"
        )
    features["제품유형"] = product

    for column in NUMERIC_COLUMNS:
        values = source[column]
        text_values = values.astype("string").str.strip()
        empty = values.isna() | text_values.eq("")
        numeric = pd.to_numeric(values, errors="coerce")
        malformed = ~empty & numeric.isna()
        non_finite = numeric.notna() & ~np.isfinite(numeric.astype(float))
        if empty.any():
            issues.append(f"{column} 빈값 (행 {_row_numbers(empty)})")
        if malformed.any():
            issues.append(f"{column} 숫자가 아닌 값 (행 {_row_numbers(malformed)})")
        if non_finite.any():
            issues.append(f"{column} 유한한 숫자가 아닙니다 (행 {_row_numbers(non_finite)})")
        features[column] = numeric

    if issues:
        raise DataValidationError("입력 자료를 확인해 주세요:\n- " + "\n- ".join(issues))
    return features


def train_and_evaluate(frame: pd.DataFrame) -> TrainedModel:
    """자료를 층화 분할하고, 학습 부분으로만 전처리와 모델을 학습한다."""
    missing_target = TARGET_COLUMN not in frame.columns
    if missing_target:
        raise DataValidationError(f"필수 정답 열이 없습니다: {TARGET_COLUMN}")

    features = _validated_features(frame)
    raw_target = frame[TARGET_COLUMN]
    target = pd.to_numeric(raw_target, errors="coerce")
    invalid_target = target.isna() | ~target.isin([0, 1])
    if invalid_target.any():
        raise DataValidationError(
            f"{TARGET_COLUMN}은 빈값 없이 0 또는 1이어야 합니다 "
            f"(행 {_row_numbers(invalid_target)})."
        )
    target = target.astype(int)
    counts = target.value_counts()
    if set(counts.index) != {0, 1} or int(counts.min()) < 2:
        raise DataValidationError("학습 자료에는 정상·고장 자료가 각각 2건 이상 필요합니다.")

    try:
        x_train, x_evaluation, y_train, y_evaluation = train_test_split(
            features,
            target,
            test_size=0.2,
            random_state=42,
            stratify=target,
        )
    except ValueError as error:
        raise DataValidationError(f"학습/평가 자료를 나눌 수 없습니다: {error}") from error

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "product_type",
                OneHotEncoder(
                    categories=[PRODUCT_TYPES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["제품유형"],
            ),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    classifier = pipeline.named_steps["classifier"]
    failure_class_index = list(classifier.classes_).index(1)
    failure_scores = pipeline.predict_proba(x_evaluation)[:, failure_class_index]
    evaluation_predictions = (failure_scores >= 0.5).astype(int)
    baseline_predictions = np.zeros(len(y_evaluation), dtype=int)

    def calculate_metrics(predictions: np.ndarray) -> dict[str, float]:
        return {
            "정확도": float(accuracy_score(y_evaluation, predictions)),
            "고장 재현율": float(recall_score(y_evaluation, predictions, zero_division=0)),
            "정밀도": float(precision_score(y_evaluation, predictions, zero_division=0)),
            "F1": float(f1_score(y_evaluation, predictions, zero_division=0)),
        }

    matrix = confusion_matrix(y_evaluation, evaluation_predictions, labels=[0, 1])
    confusion = pd.DataFrame(
        matrix,
        index=["실제 정상", "실제 고장"],
        columns=["정상 예측", "고장 예측"],
    )
    train_ranges = {
        column: (float(x_train[column].min()), float(x_train[column].max()))
        for column in NUMERIC_COLUMNS
    }
    defaults = {
        column: float(x_train[column].median()) for column in NUMERIC_COLUMNS
    }

    return TrainedModel(
        pipeline=pipeline,
        metrics=calculate_metrics(evaluation_predictions),
        baseline_metrics=calculate_metrics(baseline_predictions),
        confusion=confusion,
        train_ranges=train_ranges,
        defaults=defaults,
        train_counts={int(label): int(count) for label, count in y_train.value_counts().items()},
        evaluation_counts={
            int(label): int(count)
            for label, count in y_evaluation.value_counts().items()
        },
    )


def predict_rows(model: TrainedModel, frame: pd.DataFrame) -> pd.DataFrame:
    """검증한 여섯 입력값으로 예측하고 학습 범위 이탈 여부를 덧붙인다."""
    features = _validated_features(frame)
    classifier = model.pipeline.named_steps["classifier"]
    failure_class_index = list(classifier.classes_).index(1)
    scores = model.pipeline.predict_proba(features)[:, failure_class_index]
    results = frame.loc[:, [ID_COLUMN]].copy() if ID_COLUMN in frame.columns else pd.DataFrame(index=frame.index)
    results = pd.concat([results, features], axis=1)
    results["고장 클래스 모델 점수 (0~1)"] = scores
    results["분류 결과"] = np.where(scores >= 0.5, "고장으로 예측", "정상으로 예측")

    for column in NUMERIC_COLUMNS:
        lower, upper = model.train_ranges[column]
        outside = (features[column] < lower) | (features[column] > upper)
        if column == NUMERIC_COLUMNS[0]:
            out_of_range = outside.copy()
            out_of_range_features = pd.Series("", index=features.index, dtype="object")
        else:
            out_of_range |= outside
        out_of_range_features.loc[outside] = out_of_range_features.loc[outside].apply(
            lambda current: ", ".join(filter(None, [current, column]))
        )
    results["학습 범위 밖 여부"] = out_of_range
    results["범위 밖 특성"] = out_of_range_features.replace("", "없음")
    return results
