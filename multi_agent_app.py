"""
多智能体数字人系统 - 组合任务处理
基于 LangGraph 的多Agent协作架构
实现：查询天气 -> 发送邮件 的组合任务
"""

import asyncio
import json
import os
import re
import requests
from datetime import datetime
from typing import TypedDict, Annotated
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, send_file
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END, START, add_messages
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_community.chat_message_histories import ChatMessageHistory

# ── 导入工具函数 ──────────────────────────────────────────────
import sys
sys.path.append(str(Path(__file__).parent))
from tools import send_email

load_dotenv()

# ════════════════════════════════════════════════════════════════
# 天气和时间查询工具函数
# ════════════════════════════════════════════════════════════════

CITY_CODE_MAP = {
    "北京": "101010100", "上海": "101020100", "广州": "101280101",
    "深圳": "101280601", "杭州": "101210101", "重庆": "101040100",
    "成都": "101270101", "武汉": "101200101", "南京": "101190101",
    "西安": "101110101", "苏州": "101190401", "天津": "101030100"
}

def get_weather_json(city_name: str) -> dict:
    """查询城市天气"""
    city_name = (city_name or "").strip()
    if city_name not in CITY_CODE_MAP:
        return {"code": 404, "msg": f"未找到城市：{city_name}", "data": None}
    try:
        code = CITY_CODE_MAP[city_name]
        response = requests.get(f"http://t.weather.sojson.com/api/weather/city/{code}", timeout=5)
        data = response.json()
        return {
            "code": 200,
            "msg": "查询成功",
            "data": {
                "city": data["cityInfo"]["city"],
                "temperature": data["data"]["wendu"],
                "humidity": data["data"]["shidu"],
                "today_weather": data["data"]["forecast"][0]["type"],
                "low_temperature": data["data"]["forecast"][0]["low"],
                "high_temperature": data["data"]["forecast"][0]["high"],
            }
        }
    except Exception as e:
        return {"code": 500, "msg": f"天气查询失败：{e}", "data": None}

def get_current_time() -> dict:
    """获取当前时间"""
    now = datetime.now()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return {
        "code": 200,
        "msg": "查询成功",
        "data": {
            "current_time": now.strftime("%H:%M:%S"),
            "current_date": now.strftime("%Y-%m-%d"),
            "weekday": weekdays[now.weekday()],
        }
    }

# ════════════════════════════════════════════════════════════════
# Flask 应用配置
# ════════════════════════════════════════════════════════════════

app = Flask(__name__, static_folder="public", static_url_path="")

BASE_DIR = Path(__file__).resolve().parent
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "3000"))
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

LANGUAGE_PROMPTS = {
    "zh-CN": "你是一个智能助手。当需要查询天气或发送邮件时，请按要求提取必要信息（城市名、邮箱地址等）。",
}

# ════════════════════════════════════════════════════════════════
# 多智能体共享状态定义
# ════════════════════════════════════════════════════════════════

class MultiAgentState(TypedDict):
    """多智能体共享状态"""
    messages: Annotated[list[BaseMessage], add_messages]  # 消息历史
    task_type: str           # 任务类型: weather, email, combined
    weather_result: dict     # 天气查询结果
    email_result: dict        # 邮件发送结果
    extracted_info: dict      # 提取的关键信息（城市、邮箱等）
    final_response: str       # 最终回复
    model_name: str
    language: str

# ════════════════════════════════════════════════════════════════
# 工具定义
# ════════════════════════════════════════════════════════════════

@tool
def query_weather_tool(city_name: str) -> str:
    """查询指定城市的天气信息
    
    Args:
        city_name: 城市名称，例如 北京、上海、广州、深圳
    """
    result = get_weather_json(city_name.strip())
    return json.dumps(result, ensure_ascii=False)

@tool
def send_email_tool(to_email: str, subject: str, body: str) -> str:
    """发送邮件到指定邮箱
    
    Args:
        to_email: 收件人邮箱地址
        subject: 邮件主题
        body: 邮件正文内容
    """
    result = send_email(to_email.strip(), subject.strip(), body.strip())
    return json.dumps(result, ensure_ascii=False)

# 工具列表
AGENT_TOOLS = [query_weather_tool, send_email_tool]

# ════════════════════════════════════════════════════════════════
# LLM 初始化
# ════════════════════════════════════════════════════════════════

DEFAULT_MODEL = "qwen3:8b"

def create_llm(model: str = DEFAULT_MODEL) -> ChatOllama:
    """创建 ChatOllama 实例"""
    return ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
    )

# ════════════════════════════════════════════════════════════════
# Agent 1: 任务规划器 (Coordinator)
# 负责分析用户意图，决定需要哪些子任务
# ════════════════════════════════════════════════════════════════

def coordinator_node(state: MultiAgentState) -> MultiAgentState:
    """任务规划器：分析用户输入，决定任务类型和提取关键信息"""
    messages = state["messages"]
    user_input = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            user_input = msg.content
            break
    
    # 构建分析提示
    analysis_prompt = f"""分析以下用户输入，判断任务类型并提取关键信息：

用户输入：{user_input}

任务类型判断：
- 如果只涉及天气查询：task_type = "weather"
- 如果只涉及发送邮件：task_type = "email"  
- 如果同时涉及天气查询和发送邮件（即组合任务）：task_type = "combined"

信息提取：
- 如果涉及天气：提取城市名称
- 如果涉及邮件：提取收件人邮箱、邮件主题、邮件正文

请以JSON格式输出：
{{
    "task_type": "weather/email/combined",
    "extracted_info": {{
        "city": "城市名（如果有）",
        "to_email": "邮箱地址（如果有）",
        "subject": "邮件主题（如果有）",
        "body": "邮件正文（如果有）"
    }}
}}

只输出JSON，不要其他内容。"""
    
    llm = create_llm(state["model_name"])
    response = llm.invoke([HumanMessage(content=analysis_prompt)])
    
    # 解析JSON响应
    try:
        # 提取JSON
        content = response.content.strip()
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            parsed = json.loads(json_match.group())
            task_type = parsed.get("task_type", "unknown")
            extracted_info = parsed.get("extracted_info", {})
        else:
            task_type = "unknown"
            extracted_info = {}
    except Exception as e:
        print(f"[Coordinator] 解析失败: {e}")
        task_type = "unknown"
        extracted_info = {}
    
    print(f"[Coordinator] 任务类型: {task_type}, 提取信息: {extracted_info}")
    
    return {
        "task_type": task_type,
        "extracted_info": extracted_info,
        "messages": messages + [response]
    }

# ════════════════════════════════════════════════════════════════
# Agent 2: 天气查询Agent
# ════════════════════════════════════════════════════════════════

def weather_node(state: MultiAgentState) -> MultiAgentState:
    """天气查询Agent：从提取的信息中获取城市并查询天气"""
    extracted_info = state.get("extracted_info", {})
    city = extracted_info.get("city", "")
    
    if not city:
        return {
            "weather_result": {"code": 400, "msg": "未提供城市名称"},
            "messages": state["messages"]
        }
    
    # 直接调用天气查询工具
    weather_data = get_weather_json(city)
    print(f"[WeatherAgent] 查询结果: {weather_data}")
    
    return {
        "weather_result": weather_data,
        "messages": state["messages"]
    }

# ════════════════════════════════════════════════════════════════
# Agent 3: 邮件Agent
# ════════════════════════════════════════════════════════════════

def email_node(state: MultiAgentState) -> MultiAgentState:
    """邮件Agent：根据提取的信息发送邮件"""
    extracted_info = state.get("extracted_info", {})
    to_email = extracted_info.get("to_email", "")
    subject = extracted_info.get("subject", "")
    body = extracted_info.get("body", "")
    
    # 如果邮件正文为空，尝试使用天气结果
    if not body and state.get("weather_result", {}).get("code") == 200:
        weather = state["weather_result"]["data"]
        body = f"""您好，以下是今日天气信息：

城市：{weather.get('city', '未知')}
天气：{weather.get('today_weather', '未知')}
温度：{weather.get('low_temperature', '')} ~ {weather.get('high_temperature', '')}
湿度：{weather.get('humidity', '未知')}

此邮件由AI数字人助手发送。"""
        # 更新提取的信息
        extracted_info["body"] = body
        if not subject:
            subject = f"今日天气提醒 - {weather.get('city', '')}"
            extracted_info["subject"] = subject
    
    if not to_email:
        return {
            "email_result": {"code": 400, "msg": "未提供收件人邮箱"},
            "messages": state["messages"]
        }
    
    if not subject:
        subject = "来自AI数字人的消息"
    if not body:
        body = "您好，这是一封来自AI数字人助手的邮件。"
    
    # 发送邮件
    result_str = send_email(to_email, subject, body)
    print(f"[EmailAgent] 发送结果: {result_str}")
    
    # 解析JSON结果
    try:
        result = json.loads(result_str)
    except:
        result = {"code": 500, "msg": result_str}
    
    return {
        "email_result": result,
        "extracted_info": extracted_info,
        "messages": state["messages"]
    }

# ════════════════════════════════════════════════════════════════
# Agent 4: 响应生成Agent
# ════════════════════════════════════════════════════════════════

def response_node(state: MultiAgentState) -> MultiAgentState:
    """响应生成Agent：综合所有结果生成最终回复"""
    task_type = state.get("task_type", "")
    weather_result = state.get("weather_result", {})
    email_result = state.get("email_result", {})
    extracted_info = state.get("extracted_info", {})
    
    # 构建回复内容
    reply_parts = []
    
    if task_type == "weather":
        if weather_result.get("code") == 200:
            data = weather_result["data"]
            reply_parts.append(f"为您查询到{data.get('city', '该城市')}的天气：")
            reply_parts.append(f"今天天气{data.get('today_weather', '未知')}")
            reply_parts.append(f"温度{data.get('low_temperature', '')} ~ {data.get('high_temperature', '')}")
            reply_parts.append(f"湿度{data.get('humidity', '未知')}")
        else:
            reply_parts.append(f"天气查询失败：{weather_result.get('msg', '未知错误')}")
    
    elif task_type == "email":
        if email_result.get("code") == 200:
            reply_parts.append(f"邮件已成功发送到 {extracted_info.get('to_email', '')}")
            reply_parts.append(f"主题：{extracted_info.get('subject', '无')}")
        else:
            reply_parts.append(f"邮件发送失败：{email_result.get('msg', '未知错误')}")
    
    elif task_type == "combined":
        # 组合任务：先查天气再发邮件
        if weather_result.get("code") == 200:
            data = weather_result["data"]
            reply_parts.append(f"为您查询到{data.get('city', '该城市')}的天气：")
            reply_parts.append(f"今天天气{data.get('today_weather', '未知')}")
            reply_parts.append(f"温度{data.get('low_temperature', '')} ~ {data.get('high_temperature', '')}")
            reply_parts.append(f"湿度{data.get('humidity', '未知')}")
            reply_parts.append("")
        
        if email_result.get("code") == 200:
            reply_parts.append(f"已将天气信息发送到 {extracted_info.get('to_email', '')}")
        else:
            reply_parts.append(f"邮件发送状态：{email_result.get('msg', '未知错误')}")
    
    final_response = "\n".join(reply_parts) if reply_parts else "任务处理完成，但没有需要回复的内容。"
    
    return {
        "final_response": final_response,
        "messages": state["messages"] + [AIMessage(content=final_response)]
    }

# ════════════════════════════════════════════════════════════════
# 路由条件判断
# ════════════════════════════════════════════════════════════════

def route_after_coordinator(state: MultiAgentState) -> str:
    """根据任务类型决定后续路由"""
    task_type = state.get("task_type", "")
    
    if task_type == "weather":
        return "weather"
    elif task_type == "email":
        return "email"
    elif task_type == "combined":
        return "combined"
    else:
        return "response"

def route_after_tasks(state: MultiAgentState) -> str:
    """任务完成后进入响应生成"""
    return "response"

# ════════════════════════════════════════════════════════════════
# 构建多智能体图
# ════════════════════════════════════════════════════════════════

def build_multi_agent_graph():
    """构建多智能体协作图"""
    graph = StateGraph(MultiAgentState)
    
    # 添加节点
    graph.add_node("coordinator", coordinator_node)
    graph.add_node("weather", weather_node)
    graph.add_node("email", email_node)
    graph.add_node("response", response_node)
    
    # 设置入口
    graph.set_entry_point("coordinator")
    
    # 路由：coordinator -> 根据任务类型分发
    graph.add_conditional_edges(
        "coordinator",
        route_after_coordinator,
        {
            "weather": "weather",
            "email": "email",
            "combined": "weather",  # 组合任务先查天气
            "response": "response"
        }
    )
    
    # weather -> email (组合任务)
    graph.add_edge("weather", "email")
    
    # email -> response
    graph.add_edge("email", "response")
    
    # weather -> response (单独天气任务)
    graph.add_edge("weather", "response")
    
    # response -> END
    graph.add_edge("response", END)
    
    return graph.compile()

# 缓存编译后的图
_compiled_graph = None

def get_multi_agent_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_multi_agent_graph()
    return _compiled_graph

# ════════════════════════════════════════════════════════════════
# 会话管理
# ════════════════════════════════════════════════════════════════

_session_store = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]

# ════════════════════════════════════════════════════════════════
# Flask API 路由
# ════════════════════════════════════════════════════════════════

@app.post("/api/chat")
def api_chat():
    """多智能体聊天接口 - 处理组合任务（兼容原有前端）"""
    try:
        body = request.get_json(silent=True) or {}
        user_input = ""
        messages = body.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_input = msg.get("content", "").strip()
                break
        
        if not user_input:
            return jsonify({"reply": "请输入您的问题。"})
        
        session_id = body.get("session_id", "default")
        model = body.get("model", DEFAULT_MODEL)
        language = body.get("language", "zh-CN")
        
        # 获取会话历史
        history = get_session_history(session_id)
        
        # 构建初始状态
        initial_state = {
            "messages": list(history.messages) + [HumanMessage(content=user_input)],
            "task_type": "",
            "weather_result": {},
            "email_result": {},
            "extracted_info": {},
            "final_response": "",
            "model_name": model,
            "language": language
        }
        
        # 执行多智能体图
        graph = get_multi_agent_graph()
        result = graph.invoke(initial_state)
        
        # 获取最终回复
        reply = result.get("final_response", "任务处理完成。")
        
        # 更新会话历史
        history.add_message(HumanMessage(content=user_input))
        history.add_message(AIMessage(content=reply))
        
        return jsonify({
            "reply": reply,
            "task_type": result.get("task_type", ""),
            "weather_result": result.get("weather_result", {}),
            "email_result": result.get("email_result", {})
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.get("/api/multi-agent-chat")
def api_multi_agent_chat_get():
    """多智能体状态查询"""
    return jsonify({
        "status": "ok",
        "mode": "multi-agent",
        "agents": ["coordinator", "weather", "email", "response"]
    })

@app.get("/api/tts-status")
def api_tts_status():
    """TTS状态查询（兼容前端）"""
    return jsonify({"ready": True, "voice": "Microsoft Edge-TTS"})

@app.get("/")
def index():
    return send_from_directory(BASE_DIR / "public", "index.html")

# ════════════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("多智能体数字人系统启动")
    print("支持组合任务：查询天气 -> 发送邮件")
    print("=" * 60)
    app.run(host=HOST, port=PORT, debug=False)
