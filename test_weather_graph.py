"""API 키 없이 가짜 모델과 가짜 날씨로 그래프 경로를 확인해요."""

import unittest

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from weather_graph import WeatherError, ask

FAKE_WEATHER = {"지역": "부산광역시 (대한민국)", "하늘": "맑음", "최고기온": 12, "최저기온": 3, "강수확률": 10}


def fake_fetch(place_en, day):
    assert place_en == "Busan" and day == 1
    return FAKE_WEATHER


class WeatherGraphTest(unittest.TestCase):
    def test_weather_path(self):
        model = FakeListChatModel(responses=[
            "weather", '{"place": "부산", "place_en": "Busan", "day": 1}', "맑아요. 가벼운 코트를 추천해요.",
        ])
        result = ask("내일 부산 뭐 입고 가?", model=model, fetch_weather=fake_fetch)
        self.assertEqual(result["steps"], ["classify", "extract_place", "fetch_weather", "suggest_ideas"])
        self.assertEqual(result["weather"], FAKE_WEATHER)
        self.assertIn("코트", result["answer"])

    def test_general_path(self):
        model = FakeListChatModel(responses=["general", "LangGraph는 노드를 잇는 도구예요."])
        result = ask("LangGraph가 뭐야?", model=model, fetch_weather=fake_fetch)
        self.assertEqual(result["steps"], ["classify", "answer_general"])
        self.assertNotIn("weather", result)

    def test_place_not_found_stops(self):
        def not_found(place_en, day):
            raise WeatherError("'Nowhere' 지역을 찾지 못했어요.")

        model = FakeListChatModel(responses=["weather", '{"place": "없는곳", "place_en": "Nowhere", "day": 0}'])
        result = ask("없는곳 날씨", model=model, fetch_weather=not_found)
        self.assertEqual(result["steps"], ["classify", "extract_place", "fetch_weather"])
        self.assertIn("찾지 못했어요", result["error"])

    def test_bad_classification_stops(self):
        model = FakeListChatModel(responses=["음..."])
        result = ask("?", model=model, fetch_weather=fake_fetch)
        self.assertEqual(result["steps"], ["classify"])
        self.assertIn("error", result)

    def test_empty_question(self):
        with self.assertRaises(WeatherError):
            ask("   ", model=FakeListChatModel(responses=[]))


if __name__ == "__main__":
    unittest.main()
