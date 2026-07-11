"""
agent_manager.py — Manual tool-calling loop with direct streaming.

Replaces the LangGraph astream_events approach (which has beta issues)
with a reliable manual loop:

  1. Call LLM with tools → get response
  2. If response has tool_calls → execute tools, loop back to step 1
  3. If response is text → stream tokens to user
  4. Max 5 iterations to prevent infinite loops

Event types emitted by run_chat_pipeline():
  {"type": "tool_start",  "tool_name": "create_booking"}
  {"type": "tool_result", "tool_name": "create_booking", "content": "..."}
  {"type": "token",       "content": "H"}
  {"type": "done"}
  {"type": "error",       "content": "Agent not found."}
"""

import json
from typing import AsyncGenerator, List, Dict
from sqlalchemy.orm import Session
from loguru import logger

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    BaseMessage, HumanMessage, SystemMessage, AIMessage, ToolMessage
)
from langchain_core.tools import BaseTool

from app.core.config import settings
from app.models.models import Agent
from app.inference.tools import (
    make_search_knowledge_base_tool,
    create_booking,
    cancel_booking,
    check_booking_status,
    send_information,
    escalate_to_human_agent,
)

MAX_TOOL_ITERATIONS = 5  # Safety limit to prevent infinite tool loops


def _get_tools(tenant_id: str, agent_id: str) -> List:
    """Build the tool list scoped to this tenant + agent."""
    return [
        make_search_knowledge_base_tool(tenant_id, agent_id),
        create_booking,
        cancel_booking,
        check_booking_status,
        send_information,
        escalate_to_human_agent,
    ]


def _execute_tool(tools: List, tool_name: str, tool_args: dict) -> str:
    """Find and execute a tool by name. Returns the result as a string."""
    for t in tools:
        if t.name == tool_name:
            try:
                result = t.invoke(tool_args)
                return str(result)
            except Exception as e:
                logger.error(f"Tool '{tool_name}' execution error: {e}")
                return f"Error executing {tool_name}: {str(e)}"
    return f"Tool '{tool_name}' not found."


# ─── Main Pipeline Entry Point ────────────────────────────────────────────────

async def run_chat_pipeline(
    agent_id: str,
    tenant_id: str,
    user_message: str,
    history: List[Dict[str, str]],
    db: Session,
) -> AsyncGenerator[str, None]:
    """
    Full agent pipeline for one conversation turn.
    Yields structured JSON strings for the SSE endpoint to forward.

    Uses a manual tool-calling loop instead of LangGraph's astream_events
    for reliability. The final answer is streamed token-by-token using
    the LLM's async streaming API.

    Event types emitted:
      {"type": "tool_start",  "tool_name": "create_booking"}
      {"type": "tool_result", "tool_name": "create_booking", "content": "..."}
      {"type": "token",       "content": "H"}
      {"type": "done"}
      {"type": "error",       "content": "Agent not found."}
    """
    # 1. Load agent from DB
    agent = db.query(Agent).filter(
        Agent.id == agent_id,
        Agent.tenant_id == tenant_id,
    ).first()

    if not agent:
        yield json.dumps({"type": "error", "content": "Agent not found or access denied."})
        return

    logger.info(f"Chat pipeline | agent={agent.name} | tenant={tenant_id} | msg='{user_message[:60]}...'")

    # 2. Build LLM and tools
    llm = ChatOpenAI(
        model=settings.langchain_model_name,
        api_key=settings.nvidia_api_key,
        base_url=settings.vllm_base_url,
        temperature=0.7,
        max_tokens=1024,
        streaming=True,
        request_timeout=120,
    )

    tools = _get_tools(tenant_id, agent_id)
    llm_with_tools = llm.bind_tools(tools)

    # 3. Convert history to LangChain messages (cap to last 10 turns = 20 messages)
    messages: List[BaseMessage] = [SystemMessage(content=agent.system_prompt)]
    for msg in history[-(10 * 2):]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    messages.append(HumanMessage(content=user_message))

    # 4. Tool-calling loop (non-streaming for tool iterations, streaming for final answer)
    try:
        for iteration in range(MAX_TOOL_ITERATIONS):
            logger.info(f"LLM call iteration {iteration + 1}/{MAX_TOOL_ITERATIONS}")

            # Call LLM (non-streaming) to decide: text or tool call?
            response = await llm_with_tools.ainvoke(messages)

            # ── If LLM wants to call tools ────────────────────────────────
            if response.tool_calls:
                # Add the AI message (with tool_calls) to conversation
                messages.append(response)

                for tc in response.tool_calls:
                    tool_name = tc["name"]
                    tool_args = tc["args"]
                    tool_call_id = tc["id"]

                    logger.info(f"Tool call: {tool_name}({json.dumps(tool_args)[:100]})")

                    # Emit tool_start event to frontend
                    yield json.dumps({"type": "tool_start", "tool_name": tool_name})

                    # Execute the tool
                    result = _execute_tool(tools, tool_name, tool_args)
                    logger.info(f"Tool {tool_name} completed, result length: {len(result)}")

                    # Emit tool_result event to frontend
                    yield json.dumps({
                        "type": "tool_result",
                        "tool_name": tool_name,
                        "content": result,
                    })

                    # Add tool result to conversation for next LLM call
                    messages.append(ToolMessage(
                        content=result,
                        tool_call_id=tool_call_id,
                    ))

                # Loop back to call LLM again with tool results
                continue

            # ── LLM produced a text response (no tool calls) ──────────────
            # Now stream the final answer token-by-token for real-time UX
            else:
                logger.info("LLM produced final text response, streaming tokens...")

                # Remove the non-streamed response from messages (we'll re-generate it streamed)
                # Stream the final answer
                async for chunk in llm_with_tools.astream(messages):
                    if chunk.content:
                        # Skip chunks that are tool-call deltas
                        has_tool_calls = (
                            (hasattr(chunk, "tool_calls") and chunk.tool_calls) or
                            (hasattr(chunk, "tool_call_chunks") and chunk.tool_call_chunks)
                        )
                        if not has_tool_calls:
                            yield json.dumps({"type": "token", "content": chunk.content})

                yield json.dumps({"type": "done"})
                return

        # If we exhausted all iterations (too many tool calls)
        logger.warning("Max tool iterations reached, forcing final response")
        yield json.dumps({
            "type": "token",
            "content": "I apologize, but I'm having trouble processing your request. Could you please try rephrasing it?"
        })
        yield json.dumps({"type": "done"})

    except Exception as e:
        logger.error(f"Agent pipeline error: {type(e).__name__}: {e}")
        yield json.dumps({"type": "error", "content": f"Sorry, an error occurred: {str(e)}"})
