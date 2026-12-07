# 🌤️ 날씨 아이디어 챗봇 (LangGraph)

목요일 LangGraph 수업 예제(`graph.py`의 분류 라우터, 조건부 엣지, 오류 시 `stop`)를 바탕으로 만든 날씨 챗봇입니다.
질문을 Claude가 분류하고, 날씨 질문이면 지역과 날짜를 뽑아 [Open-Meteo](https://open-meteo.com/)(무료·키 없음)에서 실제 날씨를 가져온 뒤 옷차림·챙길 것·활동 아이디어를 알려 줍니다.

```mermaid
flowchart LR
    S([START]) --> C[classify]
    C -- weather --> E[extract_place<br/>지역·날짜 JSON]
    C -- general --> G[answer_general]
    E --> F[fetch_weather<br/>Open-Meteo 함수 노드]
    F --> I[suggest_ideas<br/>옷차림·활동 아이디어]
    I --> END([END])
    G --> END
    C -. error .-> END
    E -. error .-> END
    F -. error .-> END
```

## 로컬 실행

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # ANTHROPIC_API_KEY 입력
.venv/bin/python weather_graph.py "내일 부산 뭐 입고 가?"
.venv/bin/streamlit run app.py
```

테스트(API 키 없이 가짜 모델로 경로 확인): `.venv/bin/python -m unittest`

## Vercel 배포

Vercel은 Python 3.12에서 `pyproject.toml`의 진입점 `vercel_app.py`를 실행하고, 이 파일이 Streamlit 앱 `app.py`를 엽니다.
Claude API 키는 Git에 올리지 말고 Vercel 프로젝트의 **Environment Variables**에 `ANTHROPIC_API_KEY`로 등록하세요.
