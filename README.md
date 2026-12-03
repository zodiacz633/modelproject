# 설비 고장 분류 앱

Python 3.13과 Streamlit으로 만든 학습용 분류 앱입니다. 앱은 고장 여부만 분류하며, 고장까지 남은 시간이나 자동 조치를 제공하지 않습니다.

## Windows 11 설치 및 실행

1. VS Code에서 이 폴더를 열고 터미널을 엽니다 (**터미널 → 새 터미널**).
2. 가상 환경을 만들고 켭니다.

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   PowerShell 실행 정책 때문에 활성화가 막히면, 활성화 명령은 건너뛰고 아래 설치·실행 명령의 `python` 대신 `.\.venv\Scripts\python.exe`를 사용하세요.

3. 필요한 패키지를 설치합니다.

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. 앱을 실행합니다.

   ```powershell
   python -m streamlit run app.py
   ```

   브라우저가 열리면 학습 자료를 확인하고 **모델 학습하기**를 누른 뒤, 직접 입력 또는 CSV 일괄 예측을 선택하세요. 종료하려면 터미널에서 `Ctrl+C`를 누릅니다.

자동 검증을 실행하려면 터미널에서 `python -m unittest discover -s tests`를 입력하세요.

## 자료 형식

기본 학습 자료는 `data/설비_학습용.csv`입니다. 다른 학습 CSV에는 6개 입력 열과 `고장여부` 열이 필요합니다. 새 예측 CSV에는 입력 열 6개가 필요하며 `사례ID`는 선택 사항입니다. 추가 열은 모델 입력에 사용하지 않습니다. CSV의 원본 파일은 앱에서 수정하지 않습니다.

잘못된 입력이나 필수 열이 없는 파일은 오류 안내를 표시합니다. 숫자 입력 특성이 학습 자료의 범위를 벗어나면 결과에 표시합니다. 모델 점수는 검증된 실제 고장 확률이 아니므로 실제 설비 운전 판단을 대신하지 않습니다.
