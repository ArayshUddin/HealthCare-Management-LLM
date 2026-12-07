from fastapi import APIRouter

from app.api.v1.routes.admin import router as admin_router
from app.api.v1.routes.chat import router as chat_router
from app.api.v1.routes.health import router as health_router
from app.api.v1.routes.rag import router as rag_router
from app.api.v1.routes.staff_chat import router as staff_chat_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(chat_router)
api_router.include_router(staff_chat_router)
api_router.include_router(rag_router)
api_router.include_router(admin_router)
