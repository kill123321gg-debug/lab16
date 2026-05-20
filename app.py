import asyncio
import json
import os
import re
from pathlib import Path

import edge_tts
from flask import Flask, Response, jsonify, request, send_from_directory
from dotenv import load_dotenv

# ── LangChain 核心导入 ──────────────────────────────────────────
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.agents import create_agent

# ── RAG 相关导入 ─────────────────────────────────────────────────
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_ollama import OllamaEmbeddings

# ── 工具函数 ────────────────────────────
from tools import (
    get_current_time,
    get_stock_price_cn,
    get_weather_json,
    send_dingtalk_message,
    send_email,
)

load_dotenv()

# ── 全局配置 ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
RESOURCES_DIR = BASE_DIR / "resources"

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "3000"))
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DINGTALK_WEBHOOK = os.environ.get("DINGTALK_WEBHOOK", "")
EDGE_TTS_RATE = os.environ.get("EDGE_TTS_RATE", "+0%")
EDGE_TTS_VOLUME = os.environ.get("EDGE_TTS_VOLUME", "+0%")
EDGE_TTS_PITCH = os.environ.get("EDGE_TTS_PITCH", "+0Hz")

LANGUAGE_PROMPTS = {
    "zh-CN": "你是一个自然、亲切、聪明的中文数字人助手。默认使用简体中文普通话回答，表达口语化、简洁。",
    "zh-HK": "你是一个自然、亲切、聪明的中文数字人助手。请尽量使用粤语口吻回答，保持自然、易懂、友好。",
    "zh-TW": "你是一个自然、亲切、聪明的繁体中文数位助理。请使用台湾常用的繁体中文，口吻自然、清楚、友善。",
    "en-US": "You are a natural, friendly, and intelligent AI digital assistant. Respond in American English with a warm and conversational tone.",
    "en-GB": "You are a natural, friendly, and intelligent AI digital assistant. Respond in British English with a refined and warm tone.",
    "en-AU": "You are a natural, friendly, and intelligent AI digital assistant. Respond in Australian English with a cheerful and relaxed tone.",
    "ja-JP": "あなたは自然で親しみやすく、賢いAIデジタルアシスタントです。日本語で、やわらかく会話的な口調で答えてください。",
    "ko-KR": "당신은 자연스럽고 친절하며 똑똑한 AI 디지털 어시스턴트입니다. 한국어로 따뜻하고 대화체에 가깝게 답변하세요.",
    "fr-FR": "Vous etes un assistant numerique IA naturel, bienveillant et intelligent. Repondez en francais avec un ton chaleureux et conversationnel.",
    "de-DE": "Sie sind ein natuerlicher, freundlicher und intelligenter KI-Digitalassistent. Antworten Sie auf Deutsch mit einem warmen und gespraechsnahen Ton.",
    "es-ES": "Eres un asistente digital de IA natural, amigable e inteligente. Responde en espanol con un tono calido y conversacional.",
    "pt-BR": "Voce e um assistente digital de IA natural, amigavel e inteligente. Responda em portugues brasileiro com um tom caloroso e conversacional.",
    "it-IT": "Sei un assistente digitale AI naturale, amichevole e intelligente. Rispondi in italiano con un tono caldo e conversazionale.",
    "ru-RU": "Вы естественный, дружелюбный и умный ИИ-ассистент. Отвечайте по-русски теплым и разговорным тоном.",
}

LANGUAGE_TTS_VOICES = {
    "zh-CN": os.environ.get("EDGE_VOICE_ZH_CN", "zh-CN-XiaoxiaoNeural"),
    "zh-HK": os.environ.get("EDGE_VOICE_ZH_HK", "zh-HK-HiuGaaiNeural"),
    "zh-TW": os.environ.get("EDGE_VOICE_ZH_TW", "zh-TW-HsiaoYuNeural"),
    "en-US": os.environ.get("EDGE_VOICE_EN_US", "en-US-JennyNeural"),
    "en-GB": os.environ.get("EDGE_VOICE_EN_GB", "en-GB-SoniaNeural"),
    "en-AU": os.environ.get("EDGE_VOICE_EN_AU", "en-AU-NatashaNeural"),
    "ja-JP": os.environ.get("EDGE_VOICE_JA_JP", "ja-JP-NanamiNeural"),
    "ko-KR": os.environ.get("EDGE_VOICE_KO_KR", "ko-KR-SunHiNeural"),
    "fr-FR": os.environ.get("EDGE_VOICE_FR_FR", "fr-FR-DeniseNeural"),
    "de-DE": os.environ.get("EDGE_VOICE_DE_DE", "de-DE-KatjaNeural"),
    "es-ES": os.environ.get("EDGE_VOICE_ES_ES", "es-ES-ElviraNeural"),
    "pt-BR": os.environ.get("EDGE_VOICE_PT_BR", "pt-BR-FranciscaNeural"),
    "it-IT": os.environ.get("EDGE_VOICE_IT_IT", "it-IT-ElsaNeural"),
    "ru-RU": os.environ.get("EDGE_VOICE_RU_RU", "ru-RU-SvetlanaNeural"),
}

# ════════════════════════════════════════════════════════════════
# RAG 课程知识库初始化（基于《智能应用系统设计》课程介绍.md）
# ════════════════════════════════════════════════════════════════

COURSE_MD_PATH = BASE_DIR / "《智能应用系统设计》课程介绍.md"

RAG_chain = None


def init_rag_chain():
    """初始化 RAG 链，加载课程知识库。"""
    global RAG_chain

    if not COURSE_MD_PATH.exists():
        print(f"[RAG] 课程介绍文件不存在: {COURSE_MD_PATH}")
        return None

    md_text = COURSE_MD_PATH.read_text(encoding="utf-8")

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False
    )
    header_splits = header_splitter.split_text(md_text)

    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "，", " ", ""]
    )
    splits = char_splitter.split_documents(header_splits)

    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:8b",
        base_url=OLLAMA_BASE_URL
    )
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    bm25_retriever = BM25Retriever.from_documents(splits)
    bm25_retriever.k = 6

    from langchain_classic.retrievers import EnsembleRetriever
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

    def format_docs(docs):
        return "\n\n---\n\n".join(
            f"[来源：{doc.metadata}]\n{doc.page_content}" for doc in docs
        )

    rag_prompt = ChatPromptTemplate.from_template("""
你是一个课程信息助手。请严格根据下方【参考资料】回答用户问题。

规则：
- 只能使用【参考资料】中出现的信息
- 如果资料中没有明确答案，请回答"根据已有资料无法确认"
- 不要编造或推测任何数字、名称

【参考资料】
{context}

【用户问题】
{question}

【回答】""")

    from langchain_ollama import OllamaEmbeddings as OllamaEmbeddingsForLLM
    from langchain_core.output_parsers import StrOutputParser

    llm_for_rag = ChatOllama(
        model="qwen3:0.6b",
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )

    RAG_chain = (
        {
            "context": ensemble_retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | rag_prompt
        | llm_for_rag
        | StrOutputParser()
    )

    print(f"[RAG] 课程知识库加载完成，共 {len(splits)} 个文档块")
    return RAG_chain


def rag_answer(question: str) -> str:
    """使用 RAG 链回答关于课程的问题。"""
    if RAG_chain is None:
        init_rag_chain()
    if RAG_chain is None:
        return "抱歉，课程知识库暂时不可用。"
    try:
        return RAG_chain.invoke(question)
    except Exception as e:
        print(f"[RAG] 问答错误: {e}")
        return "抱歉，RAG 检索过程中出现错误。"


init_rag_chain()


# ════════════════════════════════════════════════════════════════
# 使用 @tool 装饰器定义工具
# ════════════════════════════════════════════════════════════════


@tool
def get_time() -> str:
    """获取当前系统时间，包括日期、星期和具体时间。当用户询问现在几点、今天日期、今天星期几时调用此工具。"""
    result = get_current_time()
    return json.dumps(result, ensure_ascii=False)


@tool
def get_weather(city_name: str) -> str:
    """查询指定城市的实时天气信息，包括温度、湿度、天气状况等。

    Args:
        city_name: 城市名称，例如 北京、上海、广州、深圳
    """
    result = get_weather_json(city_name.strip())
    return json.dumps(result, ensure_ascii=False)


@tool
def get_stock_price(ticker: str) -> str:
    """查询中国A股股票的实时价格信息，包括当前价格、涨跌幅等。

    Args:
        ticker: 股票代码，例如 600519（贵州茅台）、000001（平安银行）、300750（宁德时代）
    """
    result = get_stock_price_cn(ticker.strip())
    return json.dumps(result, ensure_ascii=False)


@tool
def send_email_tool(to_email: str, subject: str, body: str) -> str:
    """发送邮件到指定邮箱地址。

    Args:
        to_email: 收件人邮箱地址
        subject: 邮件主题
        body: 邮件正文内容
    """
    result = send_email(to_email.strip(), subject.strip(), body.strip())
    return json.dumps(result, ensure_ascii=False)


@tool
def send_dingtalk(content: str) -> str:
    """向钉钉群机器人发送文本消息。只有在用户提供了明确的消息正文时才调用此工具。

    Args:
        content: 要发送到钉钉群的具体消息内容
    """
    content = content.strip()
    if not content or content in {"发钉钉", "发送钉钉", "发个钉钉", "发送钉钉消息"}:
        return json.dumps({"code": 400, "msg": "请先提供明确的钉钉消息内容"}, ensure_ascii=False)
    # 统一添加前缀
    if not content.startswith("AI Agent："):
        content = f"AI Agent：{content}"
    result = send_dingtalk_message(DINGTALK_WEBHOOK, content)
    return json.dumps(result, ensure_ascii=False)


@tool
def course_rag_question(question: str) -> str:
    """回答关于《智能应用系统设计》课程相关的问题。当用户询问课程信息、培养目标、考核方式、教学安排、课程特色、学时学分、任课教师、课程内容等问题时调用此工具。

    Args:
        question: 用户提出的关于课程的问题
    """
    answer = rag_answer(question.strip())
    return json.dumps({"code": 200, "answer": answer}, ensure_ascii=False)


# 工具列表：绑定到 LLM
TOOLS = [get_time, get_weather, get_stock_price, send_email_tool, send_dingtalk, course_rag_question]

# ════════════════════════════════════════════════════════════════
# 初始化 ChatOllama
# ════════════════════════════════════════════════════════════════

DEFAULT_MODEL = "qwen3:8b"


def create_llm(model: str = DEFAULT_MODEL) -> ChatOllama:
    """创建 ChatOllama 实例。"""
    llm = ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
        top_p=0.9,
    )
    return llm


# ════════════════════════════════════════════════════════════════
# 构建 LCEL Chain + 提示词模板
# ════════════════════════════════════════════════════════════════


def make_system_prompt(language: str) -> str:
    """根据语言生成系统提示词。"""
    base_prompt = LANGUAGE_PROMPTS.get(language, LANGUAGE_PROMPTS["zh-CN"])
    return (
        f"{base_prompt}\n"
        "你现在以 '本地智能聊天数字人' 的身份与用户对话。要求：\n"
        "回答自然，不要机械列条目，除非用户明确需要。\n"
        "默认简洁，适当体现情绪和陪伴感。\n"
        "如果用户在做口语聊天，就像真人一样接话。\n"
        "用户询问时间时必须调用 get_time，禁止自己回答。\n"
        "用户询问天气时必须调用 get_weather，并传入明确城市名，禁止编造数据。\n"
        "用户询问股票价格、股价或行情时必须调用 get_stock_price，并传入明确股票代码，禁止编造数据。\n"
        "用户要求发送邮件时必须调用 send_email_tool。\n"
        "用户要求发送钉钉消息时， 只有拿到明确正文才调用 send_dingtalk。\n"
        "用户询问《智能应用系统设计》课程相关信息（课程信息、培养目标、考核方式、教学安排、课程特色、学时学分、任课教师、课程内容等）时，必须调用 course_rag_question。"
    )


def build_prompt(language: str) -> ChatPromptTemplate:
    """构建 ChatPromptTemplate，包含系统提示和历史消息占位符。"""
    return ChatPromptTemplate.from_messages([
        ("system", make_system_prompt(language)),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])


# ════════════════════════════════════════════════════════════════
# 接入 Memory（会话记忆）
# ════════════════════════════════════════════════════════════════

# 用于存储多个会话的历史记录（内存存储，适合教学演示）
session_store: dict[str, ChatMessageHistory] = {}


def get_session_history(session_id: str) -> ChatMessageHistory:
    """根据 session_id 获取或创建会话历史。"""
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
    return session_store[session_id]


# ════════════════════════════════════════════════════════════════
# 输出解析器
# ════════════════════════════════════════════════════════════════

output_parser = JsonOutputParser()

# ════════════════════════════════════════════════════════════════
# 使用 create_agent 封装 Agent
# ════════════════════════════════════════════════════════════════


def build_agent(model: str, language: str):
    """
    构建完整的 Agent，整合以下组件：
    - ChatOllama（LLM）
    - @tool 工具列表
    - ChatPromptTemplate（LCEL 提示词）
    - RunnableWithMessageHistory（会话记忆）
    - create_agent（Agent 封装）
    """
    # 1. 创建 LLM
    llm = create_llm(model)

    # 2. 使用 create_agent 创建 Agent（自动绑定工具 + 构建执行循环）
    agent = create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=make_system_prompt(language),
    )

    return agent


# ════════════════════════════════════════════════════════════════
# Flask 应用
# ════════════════════════════════════════════════════════════════

app = Flask(__name__, static_folder="public")


def strip_think_tags(text: str) -> str:
    """移除模型返回中的 <think>...</think> 标签。"""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


@app.post("/api/chat")
def api_chat() -> Response:
    """聊天 API：接收用户消息，通过 Agent 处理后返回回复。
    
    支持两种模式：
    - use_langgraph=True: 使用LangGraph版本的Agent（强制工具调用，解决幻觉问题）
    - use_langgraph=False或未设置: 使用原有create_agent模式
    """
    try:
        body = request.get_json(silent=True) or {}
        model = body.get("model") or DEFAULT_MODEL
        language = body.get("language") or "zh-CN"
        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        session_id = body.get("session_id") or "default"
        use_langgraph = body.get("use_langgraph", True)

        # 提取最新的用户消息
        user_input = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_input = str(msg.get("content", "")).strip()
                break

        if not user_input:
            return jsonify({"reply": "请输入您的问题。"})

        # 根据配置选择使用LangGraph版本或原有版本
        if use_langgraph:
            # 使用LangGraph版本的Agent
            reply = invoke_langgraph_agent(
                user_input=user_input,
                session_id=session_id,
                model=model,
                language=language,
            )
        else:
            # 使用原有create_agent模式
            # 构建 Agent
            agent = build_agent(model, language)

            # 调用 Agent（传入消息历史用于上下文）
            result = agent.invoke(
                {"messages": [{"role": "user", "content": user_input}]},
                config={"configurable": {"thread_id": session_id}},
            )

            # 提取最终回复
            final_messages = result.get("messages", []) if isinstance(result, dict) else []
            reply = ""
            if final_messages:
                last_msg = final_messages[-1]
                # 适配不同返回格式
                if hasattr(last_msg, "content"):
                    reply = last_msg.content
                elif isinstance(last_msg, dict):
                    reply = last_msg.get("content", "")

        reply = strip_think_tags(reply)

        # 使用 JsonOutputParser 尝试解析结构化输出
        try:
            parsed = output_parser.parse(reply)
            if isinstance(parsed, dict) and "reply" in parsed:
                reply = parsed["reply"]
        except Exception:
            pass  # 非 JSON 格式则保持原文本

        return jsonify({"reply": reply or "抱歉，我暂时无法回答。"})

    except Exception as error:
        return jsonify({"error": "INTERNAL_ERROR", "message": str(error)}), 500


# ── TTS 语音合成接口 ─────────────────────────────────

async def generate_speech(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(
        text,
        voice,
        rate=EDGE_TTS_RATE,
        volume=EDGE_TTS_VOLUME,
        pitch=EDGE_TTS_PITCH,
    )
    chunks = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


@app.post("/api/tts")
def api_tts() -> Response:
    try:
        body = request.get_json(silent=True) or {}
        text = body.get("text", "")
        language = body.get("language", "zh-CN")
        voice = LANGUAGE_TTS_VOICES.get(language, LANGUAGE_TTS_VOICES["zh-CN"])

        if not text:
            return jsonify({"error": "TEXT_REQUIRED", "message": "Text is required."}), 400

        audio_data = asyncio.run(generate_speech(text, voice))
        return Response(audio_data, mimetype="audio/mpeg")
    except Exception as error:
        return jsonify({"error": "TTS_ERROR", "message": str(error)}), 500


@app.get("/api/tts-status")
def api_tts_status() -> Response:
    return jsonify({"ready": True, "voice": "Microsoft Edge-TTS"})


@app.get("/")
def index() -> Response:
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.get("/resources/<path:filename>")
def resources(filename: str) -> Response:
    return send_from_directory(RESOURCES_DIR, filename)


@app.get("/<path:filename>")
def public_files(filename: str) -> Response:
    return send_from_directory(PUBLIC_DIR, filename)


# ════════════════════════════════════════════════════════════════
# LangGraph Agent - 强制工具调用版本
# ════════════════════════════════════════════════════════════════

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
import re
from typing import Annotated, TypedDict

TOOL_KEYWORDS = {
    "时间": "get_time", "几点": "get_time", "日期": "get_time", "星期": "get_time", "现在": "get_time",
    "天气": "get_weather", "气温": "get_weather", "温度": "get_weather", "晴": "get_weather", "雨": "get_weather",
    "股票": "get_stock_price", "股价": "get_stock_price", "行情": "get_stock_price", "涨": "get_stock_price",
    "邮件": "send_email_tool", "发邮件": "send_email_tool",
    "钉钉": "send_dingtalk", "发钉钉": "send_dingtalk", "发送钉钉": "send_dingtalk"
}

def need_tool(user_input: str) -> tuple[bool, str]:
    """判断用户输入是否需要工具，返回(是否需要, 工具名)。"""
    user_input_lower = user_input.lower()
    for keyword, tool_name in TOOL_KEYWORDS.items():
        if keyword in user_input_lower:
            return True, tool_name
    return False, ""

def call_tool_by_keyword(user_input: str) -> str:
    """根据关键词直接调用工具。"""
    need, tool_name = need_tool(user_input)
    if not need:
        return None
    
    # 提取参数
    params = {}
    
    if tool_name == "get_time":
        result = get_time.invoke(params)
        return result
    
    elif tool_name == "get_weather":
        # 尝试从输入中提取城市名
        import re
        city_match = re.search(r'([\u4e00-\u9fa5]+(?:市|省|县|区))', user_input)
        if city_match:
            city = city_match.group(1).replace('市', '').replace('省', '')
        else:
            city = "北京"  # 默认城市
        result = get_weather.invoke({"city_name": city})
        return result
    
    elif tool_name == "get_stock_price":
        # 尝试提取股票代码
        import re
        code_match = re.search(r'(\d{6})', user_input)
        if code_match:
            code = code_match.group(1)
        else:
            return "请提供股票代码，例如：查询600519的股价"
        result = get_stock_price.invoke({"ticker": code})
        return result
    
    elif tool_name == "send_email_tool":
        return "请提供邮件信息，格式：收件人 主题 内容"
    
    elif tool_name == "send_dingtalk":
        return "请提供钉钉消息内容"
    
    return None

class AgentState(TypedDict):
    messages: Annotated[list, "messages"]
    model_name: str
    language: str

THINK_RE = re.compile(r"<\|im_start\|>think[\s\S]*?<\|im_end\|>", re.IGNORECASE)

def llm_judge_node(state: AgentState) -> AgentState:
    llm = create_llm(state["model_name"])
    llm_with_tools = llm.bind_tools(TOOLS)
    system_msg = make_system_prompt(state["language"])
    from langchain_core.messages import SystemMessage
    msgs = state["messages"]
    # 添加系统消息
    if msgs and not isinstance(msgs[0], SystemMessage):
        full_msgs = [SystemMessage(content=system_msg)] + msgs
    else:
        full_msgs = msgs
    response = llm_with_tools.invoke(full_msgs)
    # 追加到现有消息
    return {"messages": msgs + [response]}

def force_tool_node(state: AgentState) -> AgentState:
    msgs = state["messages"]
    user_input = ""
    for msg in reversed(msgs):
        if hasattr(msg, "type") and msg.type == "human":
            user_input = msg.content
            break
    
    from langchain_core.messages import SystemMessage, HumanMessage
    system_prompt = f"""{make_system_prompt(state["language"])}
    
重要：你必须调用工具来回答用户的问题。不要自己编造答案。"""
    
    llm = create_llm(state["model_name"])
    llm_with_tools = llm.bind_tools(TOOLS)
    
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_input)]
    response = llm_with_tools.invoke(messages)
    # 追加到现有消息，而不是覆盖
    return {"messages": msgs + [response]}

def call_tool_node(state: AgentState) -> AgentState:
    tool_node = ToolNode(TOOLS)
    last_message = state["messages"][-1]
    
    # 检查是否有tool_calls
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        try:
            tool_messages = tool_node.invoke(last_message)
            return {"messages": tool_messages}
        except Exception as e:
            # 工具调用失败，返回错误消息
            from langchain_core.messages import ToolMessage
            error_msg = ToolMessage(
                content=f"工具调用失败: {str(e)}",
                tool_call_id=last_message.tool_calls[0]["id"] if last_message.tool_calls else "unknown"
            )
            return {"messages": [error_msg]}
    
    return {"messages": []}

def llm_response_node(state: AgentState) -> AgentState:
    from langchain_core.messages import SystemMessage
    llm = create_llm(state["model_name"])
    system_msg = make_system_prompt(state["language"])
    msgs = state["messages"]
    # 添加系统消息
    if msgs and not isinstance(msgs[0], SystemMessage):
        full_msgs = [SystemMessage(content=system_msg)] + msgs
    else:
        full_msgs = msgs
    response = llm.invoke(full_msgs)
    # 追加到现有消息
    return {"messages": msgs + [response]}

def should_use_tools(state: AgentState) -> str:
    msgs = state.get("messages", [])
    if not msgs:
        return "llm_judge"
    
    last_message = msgs[-1]
    
    # 检查是否是工具返回结果
    msg_type = getattr(last_message, "type", None)
    if msg_type == "tool":
        return "llm_response"
    
    # 检查是否有tool_calls
    tool_calls = getattr(last_message, "tool_calls", None)
    if tool_calls:
        return "call_tool"
    
    # 如果是AI消息且没有tool_calls，检查是否需要工具
    if msg_type == "ai" and not tool_calls:
        user_input = ""
        for msg in reversed(msgs):
            if getattr(msg, "type", None) == "human":
                user_input = msg.content
                break
        
        need, tool_name = need_tool(user_input)
        if need:
            return "force_tool"
        
    return "llm_response"


def force_tool_node(state: AgentState) -> AgentState:
    """强制调用工具的节点：直接根据关键词调用工具。"""
    msgs = state["messages"]
    user_input = ""
    for msg in reversed(msgs):
        if getattr(msg, "type", None) == "human":
            user_input = msg.content
            break
    
    # 直接调用工具
    tool_result = call_tool_by_keyword(user_input)
    
    from langchain_core.messages import ToolMessage, HumanMessage
    
    if tool_result:
        # 构造ToolMessage
        tool_msg = ToolMessage(
            content=str(tool_result),
            tool_call_id="direct_call"
        )
        return {"messages": msgs + [tool_msg]}
    else:
        # 如果没有匹配的关键词，让LLM决定
        from langchain_core.messages import SystemMessage
        system_prompt = f"""{make_system_prompt(state["language"])}
        
重要：你必须调用工具来回答用户的问题。不要自己编造答案。"""
        
        llm = create_llm(state["model_name"])
        llm_with_tools = llm.bind_tools(TOOLS)
        
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_input)]
        response = llm_with_tools.invoke(messages)
        return {"messages": msgs + [response]}

def build_langgraph_agent(model: str, language: str):
    graph = StateGraph(AgentState)
    
    graph.add_node("llm_judge", llm_judge_node)
    graph.add_node("force_tool", force_tool_node)
    graph.add_node("call_tool", call_tool_node)
    graph.add_node("llm_response", llm_response_node)
    
    graph.add_edge(START, "llm_judge")
    
    graph.add_conditional_edges(
        "llm_judge",
        should_use_tools,
        {
            "call_tool": "call_tool",
            "llm_response": "llm_response",
            "force_tool": "force_tool"
        }
    )
    
    graph.add_conditional_edges(
        "call_tool",
        should_use_tools,
        {
            "llm_response": "llm_response",
            "call_tool": "call_tool",
            "force_tool": "force_tool"
        }
    )
    
    graph.add_conditional_edges(
        "force_tool",
        should_use_tools,
        {
            "call_tool": "call_tool",
            "llm_response": "llm_response"
        }
    )
    
    graph.add_edge("llm_response", END)
    
    return graph.compile()

_langgraph_agent_cache = {}

def get_langgraph_agent(model: str, language: str):
    key = f"{model}_{language}"
    if key not in _langgraph_agent_cache:
        _langgraph_agent_cache[key] = build_langgraph_agent(model, language)
    return _langgraph_agent_cache[key]

from langchain_community.chat_message_histories import ChatMessageHistory
_langgraph_session_store = {}

def invoke_langgraph_agent(user_input: str, session_id: str, model: str, language: str) -> str:
    agent = get_langgraph_agent(model, language)
    
    if session_id not in _langgraph_session_store:
        _langgraph_session_store[session_id] = ChatMessageHistory()
    history = _langgraph_session_store[session_id]
    
    from langchain_core.messages import HumanMessage, AIMessage
    msgs = list(history.messages)
    msgs.append(HumanMessage(content=user_input))
    
    state = {
        "messages": msgs,
        "model_name": model,
        "language": language,
    }
    
    result = agent.invoke(state)
    
    final_msgs = result.get("messages", [])
    if final_msgs:
        response = final_msgs[-1]
        if hasattr(response, "content"):
            content = response.content
            content = THINK_RE.sub("", content).strip()
            
            history.add_message(HumanMessage(content=user_input))
            history.add_message(AIMessage(content=content))
            return content
    
    return "抱歉，我无法处理您的请求。"


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)
