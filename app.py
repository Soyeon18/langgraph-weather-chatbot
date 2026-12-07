"""날씨 아이디어 챗봇 Streamlit 화면."""

import streamlit as st

from weather_graph import WeatherError, ask, read_api_key, run_summary

st.set_page_config(page_title="날씨 아이디어 챗봇", page_icon="🌤️")
st.title("🌤️ 날씨 아이디어 챗봇")
st.caption("LangGraph가 질문을 분류하고, 실제 날씨(Open-Meteo)를 가져와 옷차림·활동 아이디어를 알려 줘요.")

try:
    read_api_key()
except WeatherError as error:
    st.info(str(error))

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("예시 질문")
    examples = ["오늘 서울 날씨 어때?", "내일 부산 가는데 뭐 입을까?", "모레 제주도에서 뭐 하고 놀까?", "LangGraph가 뭐야?"]
    for example in examples:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example
    if st.button("대화 지우기", use_container_width=True):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("path"):
            st.caption(message["path"])
        if message.get("weather"):
            with st.expander("가져온 날씨 데이터"):
                st.json(message["weather"])
        st.markdown(message["content"])

question = st.chat_input("예: 내일 부산 뭐 입고 가?") or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        reply = {"role": "assistant"}
        try:
            with st.spinner("질문을 분류하고 날씨를 확인하고 있어요."):
                result = ask(question)
            reply["path"] = run_summary(result)
            reply["weather"] = result.get("weather")
            reply["content"] = f"⚠️ {result['error']}" if "error" in result else result["answer"]
        except WeatherError as error:
            reply["content"] = f"⚠️ {error}"

        if reply.get("path"):
            st.caption(reply["path"])
        if reply.get("weather"):
            with st.expander("가져온 날씨 데이터"):
                st.json(reply["weather"])
        st.markdown(reply["content"])
    st.session_state.messages.append(reply)
