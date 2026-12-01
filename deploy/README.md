# 웹 대전 배포

웹 대전을 **서버 없이** [GitHub Pages](https://pages.github.com)에 올린다. 비용과 서버 관리가 필요 없고, 서버가 잠들지도 않는다.

게임 코드(`src/*.py`)는 브라우저 안의 Python([Pyodide](https://pyodide.org))이 그대로 실행한다. AI 모델은 torch 대신 numpy로 계산한다(`policy.npz`). 일반 Python과 브라우저에서 같은 판을 두면 수와 판정이 모두 같다.

| 파일 | 역할 |
|---|---|
| `src/build_site.py` | 정적 사이트(`_site/`)를 만든다 |
| `web/pyworker.js` | 브라우저에서 Python을 띄우고 게임 코드를 실행한다 |
| `src/web_api.py` | 요청 처리. 서버(`web_app.py`)와 브라우저가 같이 쓴다 |
| `src/export_policy.py` | 모델을 numpy용 파일(`models/*/seed0/policy.npz`)로 내보낸다 |
| `.github/workflows/pages.yml` | `main`에 푸시하면 사이트를 만들어 Pages에 올린다 |

## 처음 한 번

1. 저장소 **Settings → Pages → Build and deployment → Source**를 **GitHub Actions**로 바꾼다.
2. `main`에 푸시한다. **Actions** 탭에서 "Pages" 작업이 끝나면(1~2분) 아래 주소에서 열린다.

```
https://<GitHub 사용자명 소문자>.github.io/WordChain/
```

비공개 저장소에서 Pages를 쓰려면 GitHub Pro가 필요하다(Student Developer Pack에 포함). 저장소가 비공개여도 **사이트 자체는 누구나 볼 수 있다.**

## 고친 뒤

- 코드나 화면을 고치면 `main`에 푸시만 하면 된다. 자동으로 다시 올라간다.
- 모델을 바꿨다면 먼저 `.venv\Scripts\python src/export_policy.py`로 `policy.npz`를 다시 만들어 함께 커밋한다.
- 게임 코드에서 새 모듈을 import하면 `src/build_site.py`의 `PY_SOURCES`에도 넣는다(테스트가 빠진 것을 잡아 준다).

## 올리기 전에 내 PC에서 확인

```
.venv\Scripts\python src/build_site.py
.venv\Scripts\python -m http.server 8000 --directory _site
```

브라우저에서 `http://127.0.0.1:8000`을 연다. 파일을 더블클릭해 여는 방식(`file://`)으로는 동작하지 않는다.

## 알아 둘 것

- **첫 로딩:** 처음 열 때 Python 실행 환경과 numpy(약 10MB)를 받느라 수 초~십수 초 걸린다. 단어 목록별 모델은 그 목록을 처음 고를 때 받는다(일상어 7.9MB, 5,015단어 6.0MB). 다시 열면 브라우저 캐시로 빨라진다.
- **속도:** 브라우저 안의 Python은 일반 Python보다 1.5~2배 느리다. 측정한 한 수 처리 시간은 최대 약 1.2초(35단어 최적해 판정)였다. 계산은 별도 작업 공간(Web Worker)에서 해서 그동안 화면이 멈추지 않는다.
- **공개 범위:** 브라우저가 게임 코드, 모델, 단어 목록을 받아 실행하므로 이 파일들은 누구나 받아 갈 수 있다. 학습 코드와 실험 결과는 사이트에 들어가지 않는다.
- **휴대폰:** 메모리를 꽤 써서 저사양 기기에서는 느릴 수 있다.
- **서버 버전:** 내 PC에서는 지금처럼 `.venv\Scripts\python src/web_app.py`로도 돌릴 수 있다. 접속자마다 게임을 따로 두므로 같은 네트워크의 다른 기기에서도 쓸 수 있다(`--host 0.0.0.0`).
