from fastapi import APIRouter, HTTPException
from typing import Any, AsyncGenerator, Optional
import json
import uuid

from agents import Runner

from ..utils.logging import get_logger
from ..utils.session_utils import create_session_if_enabled, clear_session, get_session_messages, get_session_info
from ..utils.agent_router import AgentRequest, AgentResponse, SessionMessagesResponse, _format_stream_event, _extract_usage_info, _extract_response_id

from ...deep_research_agent.orchestrator import create_main_orchestrator_agent
from ...deep_research_agent.config import DeepResearchConfig
from ...deep_research_agent.models import ResearchContext, ResearchStatus

from fastapi.responses import StreamingResponse


logger = get_logger(__name__)
router = APIRouter(prefix="/deep-research", tags=["Deep Research Agent"])


def _build_research_context(request: AgentRequest) -> ResearchContext:
    """
    Ensure a valid ResearchContext exists for the deep research agent.
    Creates a default context from environment if none provided.
    """
    print("[deep-research] _build_research_context: start")
    config = DeepResearchConfig.from_environment()
    # Enable Tavily MCP if configured via environment
    if config.tavily_api_key:
        try:
            print("[deep-research] _build_research_context: enabling Tavily MCP")
            config.enable_tavily_mcp()
        except Exception as e:
            logger.error(f"Failed enabling Tavily MCP: {e}")
            print(f"[deep-research] _build_research_context: Tavily MCP enable failed: {e}")

    session_id = request.session_id or str(uuid.uuid4())

    # If caller supplied a context dict, keep it attached on the typed context under .extra if needed
    context = ResearchContext(
        config=config,
        session_id=session_id,
        status=ResearchStatus.PENDING,
    )

    print(f"[deep-research] _build_research_context: built context for session {session_id}")
    return context


print("[deep-research] initializing orchestrator agent")
_orchestrator_agent = create_main_orchestrator_agent()
print("[deep-research] orchestrator agent initialized")


@router.post("/run", response_model=AgentResponse)
async def run_deep_research(request: AgentRequest):
    try:
        print("[deep-research] /run: received request")
        logger.info(f"Running Deep Research with input: {request.input}")

        # Sessions (SQLite) for conversation memory, if enabled
        session = create_session_if_enabled(request.session_id)
        print(f"[deep-research] /run: session {'enabled' if session else 'disabled'}; session_id={request.session_id}")

        # Ensure a typed ResearchContext for the orchestrator/tools
        research_context = _build_research_context(request)
        print(f"[deep-research] /run: built ResearchContext with session_id={research_context.session_id}")

        print("[deep-research] /run: invoking Runner.run")
        result = await Runner.run(
            starting_agent=_orchestrator_agent,
            input=request.input,
            context=research_context,
            session=session
        )
        print("[deep-research] /run: Runner.run completed")

        return AgentResponse(
            final_output=result.final_output,
            success=True,
            usage=_extract_usage_info(result),
            response_id=_extract_response_id(result),
            session_id=research_context.session_id,
        )
    except Exception as e:
        logger.error(f"Error in deep research run: {e}")
        print(f"[deep-research] /run: error: {e}")
        return AgentResponse(final_output=None, success=False, error=str(e), session_id=request.session_id)


@router.post("/stream")
async def stream_deep_research(request: AgentRequest):
    async def generate_stream() -> AsyncGenerator[str, None]:
        try:
            print("[deep-research] /stream: starting stream generation")
            session = create_session_if_enabled(request.session_id)
            print(f"[deep-research] /stream: session {'enabled' if session else 'disabled'}; session_id={request.session_id}")
            research_context = _build_research_context(request)
            print(f"[deep-research] /stream: built ResearchContext with session_id={research_context.session_id}")

            print("[deep-research] /stream: invoking Runner.run_streamed")
            stream_result = Runner.run_streamed(
                starting_agent=_orchestrator_agent,
                input=request.input,
                context=research_context,
                session=session
            )

            async for event in stream_result.stream_events():
                formatted_event = _format_stream_event(event, logger)
                if formatted_event:
                    try:
                        evt_type = formatted_event.get("type")
                    except Exception:
                        evt_type = None
                    print(f"[deep-research] /stream: event -> {evt_type}")
                    yield f"data: {json.dumps(formatted_event)}\n\n"

            completion_event = {
                "type": "stream_complete",
                "final_output": stream_result.final_output,
                "current_turn": stream_result.current_turn,
                "usage": _extract_usage_info(stream_result) if hasattr(stream_result, 'usage') else None,
                "session_id": research_context.session_id,
            }
            print("[deep-research] /stream: stream complete event emitted")
            yield f"data: {json.dumps(completion_event)}\n\n"
        except Exception as e:
            logger.error(f"Streaming error (deep research): {str(e)}")
            print(f"[deep-research] /stream: error: {e}")
            error_event = {
                "type": "error",
                "message": str(e),
                "session_id": request.session_id,
            }
            yield f"data: {json.dumps(error_event)}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Cache-Control",
        },
    )


@router.get("/session/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(session_id: str, limit: Optional[int] = None):
    try:
        print(f"[deep-research] /session GET: session_id={session_id}, limit={limit}")
        messages = await get_session_messages(session_id, limit=limit)
        if messages is None:
            print("[deep-research] /session GET: no messages (session disabled or not found)")
            return SessionMessagesResponse(
                session_id=session_id,
                messages=[],
                message_count=0,
                success=False,
                error="Session not found or sessions disabled",
            )

        serialized = []
        for m in messages:
            if isinstance(m, dict):
                serialized.append(m)
            elif hasattr(m, "__dict__"):
                serialized.append(m.__dict__)
            else:
                serialized.append({"content": str(m)})

        print(f"[deep-research] /session GET: returned {len(serialized)} messages")
        return SessionMessagesResponse(
            session_id=session_id,
            messages=serialized,
            message_count=len(serialized),
            success=True,
        )
    except Exception as e:
        logger.error(f"Error retrieving session messages: {e}")
        print(f"[deep-research] /session GET: error: {e}")
        return SessionMessagesResponse(
            session_id=session_id,
            messages=[],
            message_count=0,
            success=False,
            error=str(e),
        )


@router.delete("/session/{session_id}")
async def clear_session_route(session_id: str):
    try:
        print(f"[deep-research] /session DELETE: session_id={session_id}")
        success = clear_session(session_id)
        print(f"[deep-research] /session DELETE: success={success}")
        return {"message": f"Session {session_id} cleared successfully" if success else f"Failed to clear session {session_id}", "success": success}
    except Exception as e:
        logger.error(f"Error clearing session: {e}")
        print(f"[deep-research] /session DELETE: error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/info")
async def get_info():
    try:
        print("[deep-research] /info: building info response")
        config = DeepResearchConfig.from_environment()
        endpoints = {
            "run": "/deep-research/run",
            "stream": "/deep-research/stream",
            "get_session": "/deep-research/session/{session_id}",
            "clear_session": "/deep-research/session/{session_id}",
            "info": "/deep-research/info",
        }
        info = {
            "name": "Deep Research Agent",
            "agent_name": _orchestrator_agent.name,
            "model": _orchestrator_agent.model,
            "tools_count": len(_orchestrator_agent.tools),
            "handoffs_count": len(_orchestrator_agent.handoffs),
            "endpoints": endpoints,
            "session_config": get_session_info(),
            "config": config.to_dict(),
        }
        print("[deep-research] /info: info response ready")
        return info
    except Exception as e:
        logger.error(f"Error getting deep research agent info: {e}")
        print(f"[deep-research] /info: error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


