@echo off
rem WordChain 웹 대전 실행 (Windows). 더블클릭하면 처음 한 번 설치하고, 웹을 띄운 뒤 브라우저를 연다.
chcp 65001 >nul
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
  echo 가상환경을 만듭니다...
  py -3.12 -m venv .venv 2>nul || python -m venv .venv
  if not exist .venv\Scripts\python.exe (
    echo Python 3.10~3.12를 찾지 못했습니다. https://www.python.org 에서 3.12를 설치한 뒤 다시 실행하세요.
    pause
    exit /b 1
  )
)

rem 설치한 requirements.txt를 복사해 둔다. 저장소를 업데이트해 내용이 바뀌면 다시 설치한다.
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if errorlevel 1 (
  echo 라이브러리를 설치합니다 ^(처음 한 번, 또는 requirements.txt가 바뀌었을 때. 2~5분^)...
  .venv\Scripts\python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 goto fail
  .venv\Scripts\python -m pip install -q -r requirements.txt
  if errorlevel 1 goto fail
  copy /y requirements.txt .venv\installed.txt >nul
)

.venv\Scripts\python src\web_app.py --open
pause
exit /b 0

:fail
echo 설치에 실패했습니다. 위 오류를 확인하세요.
pause
exit /b 1
