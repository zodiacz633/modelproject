"""Streamlit 화면: 자료 확인, 모델 학습, 예측 및 결과 다운로드."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from model import (
    DataValidationError,
    FEATURE_COLUMNS,
    ID_COLUMN,
    PRODUCT_TYPES,
    TARGET_COLUMN,
    TrainedModel,
    predict_rows,
    read_csv_bytes,
    train_and_evaluate,
)

DATA_DIRECTORY = Path(__file__).parent / "data"
DEFAULT_TRAINING_FILE = DATA_DIRECTORY / "설비_학습용.csv"
METRIC_NAMES = ["정확도", "고장 재현율", "정밀도", "F1"]


def _clear_model_and_predictions() -> None:
    st.session_state["trained_model"] = None
    st.session_state["prediction_result"] = None
    st.session_state["prediction_result_signature"] = None


def _format_metric(value: float) -> str:
    return f"{value:.3f}"


st.set_page_config(page_title="설비 고장 분류", page_icon="⚙️", layout="wide")
st.title("설비 고장 분류 앱")
st.caption(
    "학습 자료로 분류 모델을 학습하고 새 입력을 확인합니다. "
    "결과는 참고용이며 실제 설비의 자동 조치나 잔여 수명 예측을 하지 않습니다."
)

training_upload = st.file_uploader(
    "학습 CSV (선택 사항: 기본 학습 자료를 바꿀 때 업로드)",
    type=["csv"],
    key="training_csv",
)

try:
    training_bytes = (
        training_upload.getvalue()
        if training_upload is not None
        else DEFAULT_TRAINING_FILE.read_bytes()
    )
except OSError as error:
    st.error(f"학습 파일을 읽을 수 없습니다: {error}")
    st.stop()

training_signature = hashlib.sha256(training_bytes).hexdigest()
if st.session_state.get("training_signature") != training_signature:
    _clear_model_and_predictions()
    st.session_state["training_signature"] = training_signature

try:
    training_data = read_csv_bytes(training_bytes)
except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
    st.error(f"학습 CSV를 읽지 못했습니다. 파일 형식과 인코딩을 확인해 주세요: {error}")
    st.stop()

st.subheader("1. 학습 자료 확인")
st.write(f"전체 {len(training_data):,}행 · {len(training_data.columns)}개 열")
st.dataframe(training_data, width="stretch", height=320)

if TARGET_COLUMN in training_data.columns:
    labels = pd.to_numeric(training_data[TARGET_COLUMN], errors="coerce")
    normal_count = int((labels == 0).sum())
    failure_count = int((labels == 1).sum())
    count_columns = st.columns(3)
    count_columns[0].metric("정상", f"{normal_count:,}건")
    count_columns[1].metric("고장", f"{failure_count:,}건")
    count_columns[2].metric("전체", f"{len(training_data):,}건")
else:
    st.warning(f"학습 자료에 필수 정답 열 `{TARGET_COLUMN}`이 없습니다.")

if st.button("모델 학습하기", type="primary"):
    with st.spinner("자료를 나누고 모델을 학습하고 있습니다..."):
        try:
            st.session_state["trained_model"] = train_and_evaluate(training_data)
            st.session_state["prediction_result"] = None
            st.session_state["prediction_result_signature"] = None
            st.success("모델 학습과 별도 평가를 마쳤습니다.")
        except DataValidationError as error:
            st.session_state["trained_model"] = None
            st.error(str(error))

trained_model: TrainedModel | None = st.session_state.get("trained_model")
if trained_model is None:
    st.info("예측하려면 먼저 `모델 학습하기`를 누르세요.")
    st.stop()

st.subheader("2. 별도 평가 자료 결과")
metric_columns = st.columns(4)
for column, name in zip(metric_columns, METRIC_NAMES):
    column.metric(name, _format_metric(trained_model.metrics[name]))

evaluation_rows = []
for name in METRIC_NAMES:
    evaluation_rows.append(
        {
            "평가 지표": name,
            "학습 모델": trained_model.metrics[name],
            "기준 (전부 정상 예측)": trained_model.baseline_metrics[name],
        }
    )
st.dataframe(pd.DataFrame(evaluation_rows).set_index("평가 지표"), width="stretch")
st.caption(
    "모델 점수는 결정나무의 고장 클래스 점수이며, 검증된 실제 고장 확률이나 "
    "현장 성능 보장을 뜻하지 않습니다."
)

confusion_columns = st.columns([1, 1])
with confusion_columns[0]:
    st.markdown("**혼동표 (행: 실제, 열: 예측)**")
    st.dataframe(trained_model.confusion, width="stretch")
    st.bar_chart(trained_model.confusion)
with confusion_columns[1]:
    missed_failures = int(trained_model.confusion.loc["실제 고장", "정상 예측"])
    false_alarms = int(trained_model.confusion.loc["실제 정상", "고장 예측"])
    st.metric("놓친 고장", f"{missed_failures}건")
    st.metric("오경보", f"{false_alarms}건")
    st.write(
        f"학습 분할 {sum(trained_model.train_counts.values()):,}건 "
        f"(정상 {trained_model.train_counts.get(0, 0):,}·"
        f"고장 {trained_model.train_counts.get(1, 0):,}), "
        f"평가 자료 {sum(trained_model.evaluation_counts.values()):,}건 중 "
        f"고장 {trained_model.evaluation_counts.get(1, 0):,}건, "
        f"정상 {trained_model.evaluation_counts.get(0, 0):,}건입니다."
    )
    st.write(
        f"전부 정상 기준은 놓친 고장 "
        f"{trained_model.evaluation_counts.get(1, 0)}건, 오경보 0건입니다."
    )

st.subheader("3. 새 입력 예측")
prediction_mode = st.radio(
    "예측 방식",
    ["직접 입력", "CSV 일괄 예측"],
    horizontal=True,
    key="prediction_mode",
)

manual_values: dict[str, object] = {}
manual_submitted = False
uploaded_prediction = None
batch_submitted = False

if prediction_mode == "직접 입력":
    with st.form("manual_prediction_form"):
        st.markdown("학습 자료 범위를 벗어난 값도 입력할 수 있으며, 결과에서 따로 표시합니다.")
        manual_values["제품유형"] = st.selectbox("제품유형", PRODUCT_TYPES)
        input_columns = st.columns(2)
        for index, feature in enumerate(FEATURE_COLUMNS[1:]):
            manual_values[feature] = input_columns[index % 2].text_input(
                feature,
                value=f"{trained_model.defaults[feature]:g}",
            )
        manual_submitted = st.form_submit_button("입력 조건 예측")
else:
    uploaded_prediction = st.file_uploader(
        "정답 열은 필요하지 않습니다. 필수 입력 열 6개가 있는 CSV를 선택하세요.",
        type=["csv"],
        key="prediction_csv",
    )
    batch_submitted = st.button("CSV 예측하기")

if prediction_mode == "직접 입력":
    current_prediction_signature = "manual:" + json.dumps(
        manual_values, ensure_ascii=False, sort_keys=True
    )
elif uploaded_prediction is not None:
    uploaded_bytes = uploaded_prediction.getvalue()
    current_prediction_signature = "csv:" + hashlib.sha256(uploaded_bytes).hexdigest()
else:
    uploaded_bytes = None
    current_prediction_signature = "csv:none"

if (
    st.session_state.get("prediction_result_signature")
    != current_prediction_signature
):
    st.session_state["prediction_result"] = None
    st.session_state["prediction_result_signature"] = current_prediction_signature

if manual_submitted:
    try:
        manual_frame = pd.DataFrame([manual_values])
        st.session_state["prediction_result"] = predict_rows(trained_model, manual_frame)
    except DataValidationError as error:
        st.error(str(error))

if batch_submitted:
    if uploaded_prediction is None:
        st.error("예측할 CSV 파일을 먼저 선택해 주세요.")
    else:
        try:
            prediction_data = read_csv_bytes(uploaded_bytes)
            st.session_state["prediction_result"] = predict_rows(
                trained_model, prediction_data
            )
        except DataValidationError as error:
            st.error(str(error))
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
            st.error(f"CSV를 읽지 못했습니다. 파일 형식과 인코딩을 확인해 주세요: {error}")

prediction_result = st.session_state.get("prediction_result")
if prediction_result is not None:
    st.subheader("예측 결과")
    out_of_range_count = int(prediction_result["학습 범위 밖 여부"].sum())
    if out_of_range_count:
        st.warning(
            f"{out_of_range_count}건에 학습한 숫자 범위 밖 값이 있습니다. "
            "이 입력에 대한 분류 신뢰도는 낮을 수 있습니다."
        )
    st.dataframe(prediction_result, width="stretch")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        result_counts = (
            prediction_result["분류 결과"]
            .value_counts()
            .reindex(["정상으로 예측", "고장으로 예측"], fill_value=0)
            .rename_axis("분류 결과")
            .to_frame("건수")
        )
        st.markdown("**분류 건수**")
        st.bar_chart(result_counts)
    with chart_columns[1]:
        st.markdown("**고장 클래스 모델 점수 (0~1)**")
        score_chart = pd.DataFrame(
            {
                "사례": [
                    str(index + 1) for index in range(len(prediction_result))
                ],
                "모델 점수": prediction_result["고장 클래스 모델 점수 (0~1)"].to_numpy(),
            }
        ).set_index("사례")
        st.bar_chart(score_chart)
    st.caption(
        "점수는 모델 내부의 분류 점수이며 검증된 실제 고장 확률이 아닙니다. "
        "학습 자료 범위 밖 표시는 숫자 입력 특성에 적용됩니다."
    )
    st.download_button(
        "예측 결과 CSV 다운로드",
        data=prediction_result.to_csv(index=False).encode("utf-8-sig"),
        file_name="설비_예측결과.csv",
        mime="text/csv",
    )
