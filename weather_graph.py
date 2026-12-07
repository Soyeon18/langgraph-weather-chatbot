"""날씨를 묻는 질문을 LangGraph로 라우팅하고, 실제 날씨로 옷차림·활동 아이디어를 주는 챗봇.

그래프 경로
    START → classify ─ weather → extract_place → fetch_weather → suggest_ideas → END
                     └ general → answer_general → END
    (어느 노드든 error가 생기면 바로 END)
"""

import argparse
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TypedDict

from anthropic import AnthropicError
from dotenv import dotenv_values
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context


class State(TypedDict, total=False):
    question: str
    topic: str  # weather | general
    place: str  # 화면에 보여 줄 지역 이름 (예: 서울)
    place_en: str  # 날씨 API 검색용 영어 도시 이름 (예: Seoul)
    day: int  # 0=오늘, 1=내일, 2=모레
    weather: dict
    answer: str
    steps: list[str]
    error: str


class WeatherError(Exception):
    """화면과 터미널에 보여 줄 오류."""


DAY_NAMES = ["오늘", "내일", "모레"]

# WMO 날씨 코드 → 한국어 설명
WEATHER_CODES = {
    0: "맑음", 1: "대체로 맑음", 2: "구름 조금", 3: "흐림",
    45: "안개", 48: "서리 안개",
    51: "약한 이슬비", 53: "이슬비", 55: "강한 이슬비",
    56: "어는 이슬비", 57: "강한 어는 이슬비",
    61: "약한 비", 63: "비", 65: "강한 비", 66: "어는 비", 67: "강한 어는 비",
    71: "약한 눈", 73: "눈", 75: "강한 눈", 77: "싸락눈",
    80: "약한 소나기", 81: "소나기", 82: "강한 소나기",
    85: "약한 눈 소나기", 86: "강한 눈 소나기",
    95: "뇌우", 96: "우박을 동반한 뇌우", 99: "강한 우박 뇌우",
}


def read_api_key():
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        env = dotenv_values(Path(__file__).with_name(".env"))
        key = (env.get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        raise WeatherError("Claude API 키가 없어요. .env 또는 Vercel 환경 변수에 ANTHROPIC_API_KEY를 설정해 주세요.")
    return key


def live_model():
    return ChatAnthropic(
        model="claude-haiku-4-5", api_key=read_api_key(), base_url="https://api.anthropic.com",
        temperature=0, max_tokens=800, max_retries=0, timeout=30,
    )


def _get_json(url, params):
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(full_url, timeout=10) as response:
        return json.load(response)


def open_meteo(place_en: str, day: int):
    """Open-Meteo(무료, 키 없음)에서 지역을 찾고 날씨를 가져와요."""
    found = _get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": place_en, "count": 1, "language": "ko"},
    ).get("results")
    if not found:
        raise WeatherError(f"'{place_en}' 지역을 찾지 못했어요. 도시 이름으로 다시 물어봐 주세요.")
    spot = found[0]

    data = _get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": spot["latitude"], "longitude": spot["longitude"], "timezone": "auto", "forecast_days": 3,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
    })
    daily = data["daily"]
    weather = {
        "지역": f"{spot['name']} ({spot.get('country', '')})",
        "날짜": f"{DAY_NAMES[day]} ({daily['time'][day]})",
        "하늘": WEATHER_CODES.get(daily["weather_code"][day], "알 수 없음"),
        "최고기온": daily["temperature_2m_max"][day],
        "최저기온": daily["temperature_2m_min"][day],
        "강수확률": daily["precipitation_probability_max"][day],
    }
    if day == 0:
        current = data["current"]
        weather.update({
            "지금기온": current["temperature_2m"],
            "체감온도": current["apparent_temperature"],
            "습도": current["relative_humidity_2m"],
            "풍속": current["wind_speed_10m"],
            "지금하늘": WEATHER_CODES.get(current["weather_code"], "알 수 없음"),
        })
    return weather


def question_prompt(instructions):
    return ChatPromptTemplate.from_messages([("system", instructions), ("human", "{question}")])


def build_graph(model, fetch_weather=open_meteo):
    def classify(state):
        prompt = question_prompt(
            "사용자 질문을 weather 또는 general 중 하나로 분류하세요. 값 하나만 출력하세요. "
            "날씨, 기온, 비·눈, 옷차림, 우산, 날씨에 맞는 활동이나 나들이를 물으면 weather입니다. "
            "날짜(오늘·내일·모레·주말)나 지역을 말하며 뭐 입을지, 뭐 하고 놀지, 어디 갈지 물어도 weather입니다. "
            "'내일 부산 뭐 입고 가?', '모레 제주도에서 뭐 하고 놀까?'는 weather입니다. "
            "날씨와 상관없는 지식·코딩·일반 질문은 general입니다. 'LangGraph가 뭐야?'는 general입니다."
        )
        topic = (prompt | model | StrOutputParser()).invoke(state).strip().lower()
        if topic not in ("weather", "general"):
            raise WeatherError("질문을 분류하지 못했어요. 다시 보내 주세요.")
        return {"topic": topic}

    def extract_place(state):
        prompt = question_prompt(
            'JSON 객체 하나만 출력하세요. 형식: {{"place": "서울", "place_en": "Seoul", "day": 0}}. '
            "place는 질문 속 지역의 한국어 이름, place_en은 날씨 API에서 검색할 영어 도시 이름입니다. "
            "구·동처럼 작은 지역이면 그 지역이 속한 도시를 쓰세요. 지역이 없으면 서울(Seoul)을 쓰세요. "
            "day는 오늘 0, 내일 1, 모레 2입니다. 언급이 없으면 0, 3일 뒤 이상이면 2를 쓰세요. "
            "코드 블록이나 설명은 쓰지 마세요."
        )
        data = (prompt | model | JsonOutputParser()).invoke(state)
        if not isinstance(data, dict) or not str(data.get("place_en", "")).strip():
            raise WeatherError("질문에서 지역을 찾지 못했어요.")
        day = data.get("day", 0)
        day = day if isinstance(day, int) and 0 <= day <= 2 else 0
        return {"place": str(data.get("place") or data["place_en"]), "place_en": str(data["place_en"]), "day": day}

    def get_weather(state):
        # 모델 없이 날씨 API만 부르는 함수 노드예요.
        try:
            return {"weather": fetch_weather(state["place_en"], state["day"])}
        except WeatherError:
            raise
        except Exception:
            raise WeatherError("날씨 정보를 가져오지 못했어요. 잠시 뒤 다시 시도해 주세요.") from None

    def suggest_ideas(state):
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "당신은 다정한 날씨 아이디어 도우미입니다. 아래 실제 날씨 데이터만 근거로 한국어로 답하세요.\n"
             "1) 한두 문장으로 날씨 요약 2) 👕 옷차림 추천 3) 🎒 챙길 것 4) 💡 이 날씨에 어울리는 활동 아이디어 2~3개.\n"
             "제목이나 # 소제목 없이 쓰고, 2)~4)는 줄마다 '- '로 시작하는 Markdown 목록으로 쓰세요. 데이터에 없는 수치는 지어내지 마세요. "
             "날짜는 데이터의 '날짜' 값(오늘·내일·모레)을 그대로 쓰세요.\n"
             "날씨 데이터: {weather_json}"),
            ("human", "{question}"),
        ])
        weather_json = json.dumps(state["weather"], ensure_ascii=False)
        answer = (prompt | model | StrOutputParser()).invoke({"question": state["question"], "weather_json": weather_json})
        return {"answer": answer}

    def answer_general(state):
        prompt = question_prompt(
            "쉬운 말로 짧게 답하세요. 마지막 줄에 이 챗봇은 날씨와 옷차림·활동 아이디어를 "
            "잘 알려 준다고 한 문장으로 안내하고, 예시 질문 하나를 들어 주세요."
        )
        return {"answer": (prompt | model | StrOutputParser()).invoke(state)}

    graph = StateGraph(State)

    def add_node(name, node):
        def run(state):
            update = {"steps": [*state.get("steps", []), name]}
            try:
                update.update(node(state))
            except WeatherError as error:
                update["error"] = str(error)
            except OutputParserException:
                update["error"] = "모델 응답을 JSON으로 읽지 못했어요. 다시 보내 주세요."
            except AnthropicError:
                update["error"] = "Claude 응답을 받지 못했어요. API 키와 연결 상태를 확인하세요."
            return update

        graph.add_node(name, run)

    add_node("classify", classify)
    add_node("extract_place", extract_place)
    add_node("fetch_weather", get_weather)
    add_node("suggest_ideas", suggest_ideas)
    add_node("answer_general", answer_general)

    def next_or_stop(next_node):
        return lambda state: "stop" if "error" in state else next_node

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify", lambda state: "stop" if "error" in state else state["topic"],
        {"weather": "extract_place", "general": "answer_general", "stop": END},
    )
    graph.add_conditional_edges("extract_place", next_or_stop("fetch_weather"),
                                {"fetch_weather": "fetch_weather", "stop": END})
    graph.add_conditional_edges("fetch_weather", next_or_stop("suggest_ideas"),
                                {"suggest_ideas": "suggest_ideas", "stop": END})
    graph.add_edge("suggest_ideas", END)
    graph.add_edge("answer_general", END)
    return graph.compile()


def ask(question: str, *, model=None, fetch_weather=open_meteo):
    question = question.strip()
    if not question:
        raise WeatherError("질문을 입력해 주세요.")
    if model is None:
        model = live_model()
    with tracing_context(enabled=False):
        return build_graph(model, fetch_weather).invoke({"question": question})


def run_summary(result: State):
    return " → ".join(["START", *result.get("steps", []), "END"])


def main():
    parser = argparse.ArgumentParser(description="날씨 질문 하나로 LangGraph 경로를 확인해요.")
    parser.add_argument("question", help="따옴표로 묶어서 입력하세요. 예: '내일 부산 뭐 입고 가?'")
    args = parser.parse_args()
    try:
        result = ask(args.question)
    except WeatherError as error:
        parser.exit(1, f"{error}\n")

    print(run_summary(result))
    if "error" in result:
        parser.exit(1, f"{result['error']}\n")
    if "weather" in result:
        print(json.dumps(result["weather"], ensure_ascii=False, indent=2))
    print(result["answer"])


if __name__ == "__main__":
    main()
