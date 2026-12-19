import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.ai.agents.doctor_availability.agent import DoctorAvailabilityAgent
from app.ai.agents.doctor_availability.extraction import StaffScheduleExtractor
from app.ai.agents.graph import ChatGraph
from app.ai.schedule_admin.pg_repository import PostgresScheduleAdminRepository
from app.ai.schedule_admin.repository import InMemoryScheduleAdminRepository
from app.ai.schedule_admin.service import ScheduleAdminService
from app.ai.memory.summarizer import ConversationSummarizer
from app.ai.services.staff_chat_service import StaffChatService
from app.ai.agents.handoff import HandoffAgent
from app.ai.handoff.pg_repository import PostgresHandoffRepository
from app.ai.handoff.repository import InMemoryHandoffRepository
from app.ai.handoff.service import HandoffService
from app.ai.agents.receptionist.agent import ReceptionistAgent
from app.ai.agents.router import MessageRouter
from app.ai.agents.receptionist.prompts import DEFAULT_EMERGENCY_REPLY
from app.ai.agents.scheduler.agent import SchedulerAgent
from app.ai.agents.scheduler.extraction import SchedulerExtractor
from app.ai.clinic.doctors import PostgresDoctorDirectory
from app.ai.conversations.pg_store import PostgresConversationStore
from app.ai.conversations.store import InMemoryConversationStore
from app.ai.scheduling.pg_repository import PostgresScheduleRepository
from app.ai.scheduling.repository import InMemoryScheduleRepository
from app.ai.scheduling.service import SchedulingService
from app.ai.llm.factory import create_llm_provider_manager
from app.ai.llm.manager import LLMProviderManager
from app.ai.rag.factory import RAGComponents, create_db_pool, create_rag_components
from app.ai.services.chat_service import ChatService
from app.api.v1.router import api_router
from app.core.auth import (
    AuthService,
    PostgresPatientDirectory,
    PostgresStaffDirectory,
    SupabaseTokenVerifier,
)
from app.core.config import Settings, get_settings
from app.core.observability import (
    REQUEST_ID_HEADER,
    RequestContextMiddleware,
    install_error_handler,
    setup_logging,
)
from app.core.rate_limit import RateLimits


def _create_auth(settings: Settings, pool) -> AuthService | None:
    api_key = settings.supabase_publishable_key.get_secret_value()
    if pool is None or not settings.supabase_url or not api_key:
        return None
    return AuthService(
        SupabaseTokenVerifier(
            settings.supabase_url, api_key, cache_seconds=settings.auth_token_cache_seconds
        ),
        PostgresStaffDirectory(pool.connection),
        PostgresPatientDirectory(pool.connection),
    )


def _create_scheduling(settings: Settings, pool) -> tuple[SchedulingService, ScheduleAdminService]:
    if settings.scheduling_backend == "postgres" and pool is not None:
        repository = PostgresScheduleRepository(pool.connection, timezone=settings.clinic_timezone)
        admin_repository = PostgresScheduleAdminRepository(pool.connection, timezone=settings.clinic_timezone)
    else:
        repository = InMemoryScheduleRepository([])  # MOCK: no doctors, nothing persisted
        admin_repository = InMemoryScheduleAdminRepository(repository)
    scheduling = SchedulingService(
        repository,
        timezone=settings.clinic_timezone,
        lead_time=timedelta(minutes=settings.booking_lead_time_minutes),
        horizon=timedelta(days=settings.booking_horizon_days),
    )
    return scheduling, ScheduleAdminService(admin_repository, timezone=settings.clinic_timezone)


def _create_chat(
    settings: Settings, llm: LLMProviderManager, rag: RAGComponents | None, pool
) -> tuple[ChatService | None, StaffChatService | None]:
    if rag is None:
        return None, None
    emergency = settings.emergency_response_text or DEFAULT_EMERGENCY_REPLY
    receptionist = ReceptionistAgent(
        llm,
        rag.search,
        PostgresDoctorDirectory(pool.connection, cache_seconds=settings.doctor_directory_cache_seconds),
        clinic_name=settings.clinic_name,
        emergency_reply=emergency,
        profile=settings.receptionist_profile,
        max_output_tokens=settings.receptionist_max_output_tokens,
        history_messages=settings.chat_history_messages,
    )
    store = (
        PostgresConversationStore(pool.connection)
        if settings.conversation_store == "postgres"
        else InMemoryConversationStore()
    )
    handoffs = HandoffService(
        PostgresHandoffRepository(pool.connection) if settings.conversation_store == "postgres"
        else InMemoryHandoffRepository(),
        llm,
        profile=settings.router_profile,
    )
    scheduling, schedule_admin = _create_scheduling(settings, pool)
    graph = ChatGraph(
        MessageRouter(llm, profile=settings.router_profile),
        receptionist,
        SchedulerAgent(scheduling, SchedulerExtractor(llm, profile=settings.scheduler_profile)),
        HandoffAgent(handoffs),
        DoctorAvailabilityAgent(schedule_admin, scheduling,
                                StaffScheduleExtractor(llm, profile=settings.staff_schedule_profile)),
        emergency_reply=emergency,
    )
    chat = ChatService(
        store, graph, handoffs, ConversationSummarizer(llm, profile=settings.router_profile),
        history_messages=settings.chat_history_messages,
        summary_every=settings.chat_summary_every,
    )
    return chat, StaffChatService(graph)


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()
    if app_settings.environment == "production" and app_settings.api_docs_enabled:
        logging.getLogger(__name__).warning("API docs are enabled in production; set API_DOCS_ENABLED=false.")

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
        if app_settings.environment == "production" or app_settings.log_json:
            setup_logging(app_settings.log_level, json_format=app_settings.log_json)
        manager = create_llm_provider_manager(app_settings)
        pool = create_db_pool(app_settings)
        rag = create_rag_components(app_settings, manager, pool)
        application.state.llm_provider_manager = manager
        application.state.db_pool = pool
        application.state.rag = rag
        application.state.auth = _create_auth(app_settings, pool)
        application.state.chat, application.state.staff_chat = _create_chat(app_settings, manager, rag, pool)
        try:
            yield
        finally:
            if application.state.auth is not None:
                await application.state.auth.aclose()
            if rag is not None:
                await rag.aclose()
            if pool is not None:
                pool.close()
            await manager.aclose()

    docs = app_settings.api_docs_enabled
    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )

    @application.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "message": "Clinic AI backend is running.",
            "health": f"{app_settings.api_v1_prefix}/ai/health",
        }

    origins = [o.strip() for o in app_settings.cors_origins.split(",") if o.strip()]
    if origins:
        # Bearer tokens, not cookies: credentials are not needed.
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", REQUEST_ID_HEADER],
            expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
        )
    application.add_middleware(RequestContextMiddleware)
    install_error_handler(application)
    application.state.settings = app_settings
    application.state.rate_limits = RateLimits(app_settings)
    application.include_router(api_router, prefix=app_settings.api_v1_prefix)
    return application


app = create_app()
