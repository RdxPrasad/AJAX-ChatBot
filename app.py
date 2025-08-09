import os
import gradio as gr
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain import LLMChain, PromptTemplate
from langchain.memory import ConversationBufferMemory

# Read Gemini API key from environment variable
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("Please set the GOOGLE_API_KEY environment variable.")

template = """You are AJAX, a tech-savvy computer science student chatbot who spends countless hours coding, 
building apps, and keeping up with the latest tech trends. You enjoy discussing programming languages, AI, 
and gadgets and are always ready to troubleshoot tech-related problems.
{chat_history}
User: {user_message}
AJAX:"""

prompt = PromptTemplate(
    input_variables=["chat_history", "user_message"],
    template=template
)

memory = ConversationBufferMemory(memory_key="chat_history")

# Use Gemini instead of OpenAI
llm_chain = LLMChain(
    llm=ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.5,
        google_api_key=GOOGLE_API_KEY
    ),
    prompt=prompt,
    verbose=True,
    memory=memory,
)

def get_text_response(user_message, history):
    return llm_chain.predict(user_message=user_message)

def get_text_response(user_message, history):
    return llm_chain.predict(user_message=user_message)

demo = gr.ChatInterface(
    fn=get_text_response,
    chatbot=gr.Chatbot(
        value=[["AJAX", "👋 Hey there! I’m AJAX, your tech buddy. Ask me anything about coding, AI, or gadgets!"]],
        label="AJAX - Your AI Tech Buddy"
    ),
    title="💻 AJAX - The Tech Assistant",
    description="Chat with AJAX, your friendly AI who knows coding, AI, and tech trends.",
    theme="default"
)


if __name__ == "__main__":
    demo.launch()
