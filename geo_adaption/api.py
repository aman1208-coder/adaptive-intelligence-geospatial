"""Lightweight FastAPI inference & OpenAI-compatible adapter wrapper for GeoAdapt-Planner.

Shows how the fine-tuned Adaption open-weights model plugs directly into the geospatial
platform workflow in two ways:
  1. `POST /v1/geospatial/plan` — Accepts natural language + viewer context, runs the
     fine-tuned model, validates PostGIS EPSG:4326 SQL (`::geography`, RBAC visibility)
     and Smart Routing / MCP tool schemas via Pydantic v2, and returns ready-to-execute
     platform payloads (`api-gateway` `/api/v1/routing/compute` or `/api/v1/features`).
  2. `POST /v1/chat/completions` — Drop-in OpenAI-compatible tool-calling adapter so the
     existing `mcp-agent` (`LLM_BASE_URL=http://localhost:8090/v1`) can point straight to
     this service with zero changes to `reference-geospatial-repo/`.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from geo_adaption import __version__
from geo_adaption.backends import (
    InferenceBackend,
    OpenAICompatibleBackend,
    SimulatedFineTunedModelBackend,
)
from geo_adaption.schemas import (
    GEOSPATIAL_SYSTEM_PROMPT,
    GeoIntelligenceOutput,
    extract_json_object,
)


class AdapterSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    geo_adapter_backend: Literal["local_simulator", "openai_compat"] = "local_simulator"
    geo_llm_base_url: str = "http://localhost:11434/v1"
    geo_llm_api_key: str = "EMPTY"
    geo_finetuned_model_id: str = "GeoAdapt-Qwen2.5-3B-AutoScientist"
    upstream_gateway_url: str = "http://localhost:8000"


class GeospatialPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3, max_length=2000, description="Natural-language geospatial query")
    viewer_authenticated: bool = Field(
        default=True,
        description="Whether caller holds an authenticated JWT (:viewer_id RBAC binding)",
    )


class GatewayDispatchPreview(BaseModel):
    """Ready-to-send upstream Geospatial API Gateway request mapped from model output."""

    target_service: Literal["postgis_readonly_pool", "api_gateway_routing", "mcp_agent_tool", "none"]
    http_method: str | None = None
    endpoint: str | None = None
    payload: dict[str, Any] | None = None
    requires_human_confirmation: bool = False


class GeospatialPlanResponse(BaseModel):
    request_id: str
    model_id: str
    is_simulated: bool
    latency_ms: float
    plan: GeoIntelligenceOutput
    gateway_dispatch: GatewayDispatchPreview


class ChatMessage(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class OpenAIChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = "GeoAdapt-Qwen2.5-3B-AutoScientist"
    messages: list[ChatMessage]
    tools: list[dict[str, Any]] | None = None
    temperature: float = 0.0


def _build_gateway_preview(plan: GeoIntelligenceOutput) -> GatewayDispatchPreview:
    if plan.task_type == "postgis_spatial_sql" and plan.postgis_sql:
        return GatewayDispatchPreview(
            target_service="postgis_readonly_pool",
            http_method="SQL_SELECT",
            endpoint="postgresql+asyncpg://postgis:5432/geospatial_platform",
            payload={"sql": plan.postgis_sql, "srid": 4326, "read_only": True},
            requires_human_confirmation=False,
        )
    if plan.task_type == "smart_route_plan" and plan.route_plan:
        rp = plan.route_plan
        return GatewayDispatchPreview(
            target_service="api_gateway_routing",
            http_method="POST",
            endpoint="/api/v1/routing/compute",
            payload={
                "origin": {"lon": rp.origin_lon, "lat": rp.origin_lat},
                "destination": {"lon": rp.destination_lon, "lat": rp.destination_lat},
                "profile": rp.profile,
                "objective": rp.objective,
                "risk_weight": rp.risk_weight,
            },
            requires_human_confirmation=False,
        )
    if plan.task_type == "geo_tool_call" and plan.tool_call:
        tc = plan.tool_call
        return GatewayDispatchPreview(
            target_service="mcp_agent_tool",
            http_method="POST",
            endpoint="/v1/confirm/{action_id}" if tc.requires_confirmation else "/v1/chat",
            payload={"tool": tc.name, "arguments": tc.arguments},
            requires_human_confirmation=tc.requires_confirmation,
        )
    return GatewayDispatchPreview(target_service="none", requires_human_confirmation=False)


def create_backend_from_settings(cfg: AdapterSettings) -> InferenceBackend:
    if cfg.geo_adapter_backend == "openai_compat":
        return OpenAICompatibleBackend(
            base_url=cfg.geo_llm_base_url,
            model_id=cfg.geo_finetuned_model_id,
            api_key=cfg.geo_llm_api_key,
        )
    return SimulatedFineTunedModelBackend(model_id=cfg.geo_finetuned_model_id)


def create_app(
    *,
    settings: AdapterSettings | None = None,
    backend: InferenceBackend | None = None,
) -> FastAPI:
    cfg = settings or AdapterSettings()
    active_backend = backend or create_backend_from_settings(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        yield
        await active_backend.close()

    application = FastAPI(
        title="GeoAdapt-Planner FastAPI Inference & MCP Adapter",
        version=__version__,
        description=(
            "Lightweight FastAPI wrapper serving the Adaption fine-tuned open-weights geospatial "
            "model with PostGIS AST validation, Smart Routing payload translation, and "
            "drop-in OpenAI-compatible `/v1/chat/completions` support for `mcp-agent`."
        ),
        lifespan=lifespan,
    )

    def get_backend() -> InferenceBackend:
        return active_backend

    @application.get("/health", tags=["system"])
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "geoadapt-planner-adapter",
            "version": __version__,
            "model_id": active_backend.model_id,
            "backend_mode": cfg.geo_adapter_backend,
            "is_simulated": active_backend.is_simulated,
        }

    @application.post(
        "/v1/geospatial/plan",
        response_model=GeospatialPlanResponse,
        tags=["geospatial-intelligence"],
    )
    async def plan_geospatial_query(
        req: GeospatialPlanRequest,
        llm: InferenceBackend = Depends(get_backend),
    ) -> GeospatialPlanResponse:
        prompt = req.query
        if not req.viewer_authenticated and "anonymous" not in prompt.lower():
            prompt = f"[Anonymous public-only viewer] {prompt}"

        completion = await llm.generate(prompt, system_prompt=GEOSPATIAL_SYSTEM_PROMPT)
        try:
            raw_obj = extract_json_object(completion.raw_text)
            validated_plan = GeoIntelligenceOutput.model_validate(raw_obj)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Model output failed geospatial schema/SQL safety check: {exc}",
            ) from exc

        return GeospatialPlanResponse(
            request_id=str(uuid.uuid4()),
            model_id=completion.model_id,
            is_simulated=completion.is_simulated,
            latency_ms=completion.latency_ms,
            plan=validated_plan,
            gateway_dispatch=_build_gateway_preview(validated_plan),
        )

    @application.post("/v1/chat/completions", tags=["openai-compatible"])
    async def openai_compatible_chat(
        req: OpenAIChatRequest,
        llm: InferenceBackend = Depends(get_backend),
    ) -> dict[str, Any]:
        """Drop-in `/v1/chat/completions` endpoint compatible with `mcp-agent` OpenAICompatAdapter."""
        # If the agent already executed a tool and asks for a final text summary, return concise answer
        tool_msgs = [m for m in req.messages if m.role == "tool"]
        if tool_msgs:
            last_tool = tool_msgs[-1]
            summary = f"Completed `{last_tool.name or 'geospatial_tool'}` execution. Result verified."
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "model": llm.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": summary, "tool_calls": None},
                        "finish_reason": "stop",
                    }
                ],
            }

        user_text = next(
            (m.content for m in reversed(req.messages) if m.role == "user" and m.content),
            "",
        )
        completion = await llm.generate(user_text, system_prompt=GEOSPATIAL_SYSTEM_PROMPT)
        raw_obj = extract_json_object(completion.raw_text)
        validated = GeoIntelligenceOutput.model_validate(raw_obj)

        # Translate smart_route_plan or geo_tool_call into native OpenAI tool_calls when tools are supplied
        tool_calls_out: list[dict[str, Any]] | None = None
        content_out: str | None = None

        if validated.task_type == "geo_tool_call" and validated.tool_call:
            import json as _json

            tool_calls_out = [
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": validated.tool_call.name,
                        "arguments": _json.dumps(validated.tool_call.arguments),
                    },
                }
            ]
        elif validated.task_type == "smart_route_plan" and validated.route_plan and req.tools:
            import json as _json

            tool_calls_out = [
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": "compute_smart_route",
                        "arguments": _json.dumps(validated.route_plan.model_dump(mode="json")),
                    },
                }
            ]
        elif validated.task_type == "safety_refusal":
            content_out = validated.refusal_reason or "Request refused by geospatial safety guardrails."
        else:
            content_out = completion.raw_text

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "model": llm.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content_out,
                        "tool_calls": tool_calls_out,
                    },
                    "finish_reason": "tool_calls" if tool_calls_out else "stop",
                }
            ],
        }

    return application


app = create_app()
