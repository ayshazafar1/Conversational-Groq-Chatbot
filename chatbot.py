# Imports

import os
import json
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

#load env
load_dotenv()
ENV_GROQ_API_KEY=os.getenv("GROQ_API_KEY").strip()

#Streamlit page config

st.set_page_config(
    page_title="Groq Chatbot(with Memory)",
    page_icon="",
    layout="centered"
)

# Custom CSS for better UI

st.markdown("""
<style>

/* Background gradient */

.stApp {
    background: linear-gradient(135deg,#0f172a,#1e293b);
    color: white;
}

/* Chat bubbles */

[data-testid="stChatMessage"] {
    border-radius: 15px;
    padding: 12px;
}

/* User bubble */

[data-testid="stChatMessage"]:has(div[data-testid="stMarkdownContainer"]) {
    background-color: #1f2937;
}

/* Assistant bubble */

[data-testid="stChatMessage"]:has(div[data-testid="stAvatarIcon-assistant"]) {
    background-color: #0ea5e9;
}

/* Buttons */

.stButton>button {
    border-radius: 10px;
    background: linear-gradient(90deg,#6366f1,#22c55e);
    color: white;
    font-weight: bold;
}

/* Download button */

.stDownloadButton>button {
    border-radius: 10px;
    background: linear-gradient(90deg,#f59e0b,#ef4444);
    color: white;
    font-weight: bold;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #020617;
}

</style>
""", unsafe_allow_html=True)


st.markdown("""
<h1 style='text-align:center;
background: linear-gradient(90deg,#6366f1,#22c55e);
-webkit-background-clip:text;
color:transparent;
font-size:42px'>
🤖 Groq AI Chatbot
</h1>
""", unsafe_allow_html=True)

st.markdown(
"<p style='text-align:center;color:gray'>Powered by Streamlit + LangChain + Groq</p>",
unsafe_allow_html=True
)
st.caption("Built with Streamlit, Langchain, Groq Cloud API")

#Sidebar Control
with st.sidebar:
    st.markdown("## ⚙️ AI Controls")
    st.caption("Configure your AI model")

    api_key_input=st.text_input(
        "GROQ API Key (optional)",
        type="password"
    )
    GROQ_API_KEY=api_key_input.strip() if api_key_input.strip() else ENV_GROQ_API_KEY

    st.success("🟢 AI System Online")

    model_name=st.selectbox (
        "Choose your Model",
        [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "mixtral-8x7b-32768",
            "gemma2-9b-it"
        ],
        index=0
    )

    st.info(f"Current Model: **{model_name}**")

    temperature=st.slider(
        "Temperature(Creativity)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1
    )

    max_tokens=st.slider(
        "Reply Length(Max Tokens)",
        min_value=100,
        max_value=1000,
        value=250,
        step=50
    )

    tone= st.selectbox(
        "Tone Preset",[
            "Friendly","Strict", "Teacher"
        ]
    )

    if tone == "Friendly":
        tone_prompt = "Respond in a friendly and warm tone."
    elif tone == "Strict":
        tone_prompt = "Respond in a strict and professional tone."
    else:
        tone_prompt = "Explain things like a teacher with simple examples."

    system_prompt=st.text_area(
        "System Prompt (Rules for the bot)",
        value="You are  helpful AI Assistant. Be Clear, correct and concise",
        height=150
    )

    if st.button("Reset System Prompt"):
        st.session_state.pop("history_store", None)
        st.rerun()

    typing_effect= st.checkbox("Enable Typing Effect", value=True)



    st.divider()

    if st.button(" 🧹 Clear Chat "):
        st.session_state.pop("history_store",None)
        st.session_state.pop("download_cache", None)
        st.rerun()

## API Key gaurd
if not GROQ_API_KEY:
    st.error("Groq API Key is missing, Add it in your .env ir paste it in the sidebar")
    st.stop()

#Chat History Store
if "history_store" not in st.session_state:
    st.session_state.history_store={}

SESSION_ID="default_session"

def get_history(session_id:str)-> InMemoryChatMessageHistory:
    if session_id not in st.session_state.history_store:
        st.session_state.history_store[session_id]= InMemoryChatMessageHistory()

    return st.session_state.history_store[session_id]

#LLM
llm=ChatGroq(
groq_api_key= GROQ_API_KEY,
model=model_name,
temperature=temperature,
max_tokens=max_tokens
)

#Prompt Template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system", "{system_prompt}{tone_prompt}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ]
)

chain= prompt | llm | StrOutputParser()

chat_with_history= RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="input",
    history_messages_key="history"
)


#Render old msgs

history_obj=get_history(SESSION_ID)

for msg in history_obj.messages:

    role=getattr(msg,"type", "")

    if role == "human":
        st.chat_message("user").write(msg.content)
    else:
        st.chat_message("assistant").write(msg.content)



#Chat Input

user_input= st.chat_input("Type your message here....")

if user_input:
    st.chat_message('user').write(user_input)

    with st.chat_message('assistant'):

        placeholder= st.empty()
        
        try:
            response_text = chat_with_history.invoke(
                {
                    "input": user_input,
                    "system_prompt": system_prompt,
                    "tone_prompt": tone_prompt
                },
                config={"configurable": {"session_id": SESSION_ID}},
            )

        except Exception as e:
            st.error(f"Model Error' {e}")
            response_text=""

        if typing_effect and response_text:
            typed=""

            for ch in response_text:
                typed+=ch
                placeholder.markdown(typed)
                time.sleep(.005)

        else:
            placeholder.write(response_text)

#Export Section

st.divider()
st.subheader("⬇️ Export Chat")


history_messages = get_history(SESSION_ID).messages

# JSON Export
export_json = []

for m in history_messages:

    role = getattr(m, "type", "")

    if role == "human":
        export_json.append({"role": "user", "text": m.content})
    else:
        export_json.append({"role": "assistant", "text": m.content})


st.download_button(
    label="Download Chat JSON",
    data=json.dumps(export_json, ensure_ascii=False, indent=2),
    file_name="chat_history.json",
    mime="application/json"
)


# TXT Export
txt_chat = ""

for m in history_messages:

    role = getattr(m, "type", "")

    if role == "human":
        txt_chat += f"User: {m.content}\n\n"
    else:
        txt_chat += f"Assistant: {m.content}\n\n"


st.download_button(
    label="Export Chat as TXT",
    data=txt_chat,
    file_name="chat_history.txt",
    mime="text/plain"
)






