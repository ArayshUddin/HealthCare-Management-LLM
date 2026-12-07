"""FastAPI dependencies: authenticated staff and configured services."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from uuid import UUID

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.ai.rag.factory import RAGComponents
from app.ai.services.chat_service import ChatService
from app.core.rate_limit import client_ip, enforce
from app.core.auth import (
    AuthenticatedUser,
    AuthError,
    AuthService,
    AuthUnavailableError,
    StaffMember,
    StaffRole,
)

_bearer = HTTPBearer(auto_error=False)


def limit_by_ip(request: Request) -> None:
    """Runs before token verification, so floods of forged tokens cannot
    make the service hammer Supabase Auth."""
    limits = request.app.state.rate_limits
    enforce(limits.ip, client_ip(request, trust_forwarded_for=limits.trust_forwarded_for))


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"}
    )


def get_auth_service(request: Request) -> AuthService:
    auth: AuthService | None = getattr(request.app.state, "auth", None)
    if auth is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication is not configured.")
    return auth


async def _verified_user_id(
    credentials: HTTPAuthorizationCredentials | None, auth: AuthService
) -> UUID:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("Missing bearer access token.")
    try:
        return await auth.verifier.verify(credentials.credentials)
    except AuthError as exc:
        raise _unauthorized(str(exc)) from exc
    except AuthUnavailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


async def get_current_patient(
    _: None = Depends(limit_by_ip),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    auth: AuthService = Depends(get_auth_service),
) -> AuthenticatedUser:
    """A signed-in user linked to a ``patients`` row (``patients.user_id``).
    Patient chat and appointments act on that patient only."""
    user_id = await _verified_user_id(credentials, auth)
    patient_id = await auth.patients.patient_id_for(user_id) if auth.patients is not None else None
    if patient_id is None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "A patient account is required.")
    return AuthenticatedUser(user_id=user_id, kind="patient", patient_id=patient_id)


def limit_chat(request: Request, user: AuthenticatedUser = Depends(get_current_patient)) -> AuthenticatedUser:
    """Per-patient chat limit (each message can cost several LLM calls)."""
    enforce(request.app.state.rate_limits.chat, f"patient:{user.patient_id}")
    return user


async def get_current_staff(
    _: None = Depends(limit_by_ip),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    auth: AuthService = Depends(get_auth_service),
) -> StaffMember:
    user_id = await _verified_user_id(credentials, auth)
    member = await auth.staff.get(user_id)
    # Same message for "not staff" and "inactive": do not reveal account state.
    if member is None or not member.active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Staff access required.")
    return member


def require_staff_role(*roles: StaffRole) -> Callable[..., Awaitable[StaffMember]]:
    async def dependency(request: Request, member: StaffMember = Depends(get_current_staff)) -> StaffMember:
        if member.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Your role cannot perform this action.")
        enforce(request.app.state.rate_limits.admin, f"staff:{member.user_id}")
        return member

    return dependency


def get_chat(request: Request) -> ChatService:
    chat: ChatService | None = getattr(request.app.state, "chat", None)
    if chat is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Chat is not configured.")
    return chat


def get_rag(request: Request) -> RAGComponents:
    rag: RAGComponents | None = getattr(request.app.state, "rag", None)
    if rag is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Knowledge base is not configured.")
    return rag
