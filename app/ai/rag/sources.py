"""Where document bytes come from: Supabase Storage (production) or a local
directory (tests and local development)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

import httpx

from app.ai.rag.schemas import DocumentRecord

MAX_DOCUMENT_BYTES = 20 * 1024 * 1024


class DocumentSourceError(RuntimeError):
    """The file could not be fetched. Message is safe to store and show."""


class DocumentSource(Protocol):
    async def fetch(self, document: DocumentRecord) -> bytes: ...


class LocalDirectorySource:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    async def fetch(self, document: DocumentRecord) -> bytes:
        path = (self._root / document.storage_path).resolve()
        if not path.is_relative_to(self._root):
            raise DocumentSourceError("Document path is outside the source directory.")
        if not path.is_file():
            raise DocumentSourceError("Document file was not found.")
        data = await asyncio.to_thread(path.read_bytes)
        if len(data) > MAX_DOCUMENT_BYTES:
            raise DocumentSourceError("Document is larger than the 20 MB limit.")
        return data


class SupabaseStorageSource:
    def __init__(
        self,
        supabase_url: str,
        secret_key: str,
        bucket: str,
        *,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._bucket = bucket
        self._client = httpx.AsyncClient(
            base_url=f"{supabase_url.rstrip('/')}/storage/v1/",
            headers={"Authorization": f"Bearer {secret_key}", "apikey": secret_key},
            timeout=timeout_seconds,
            transport=transport,
        )

    async def fetch(self, document: DocumentRecord) -> bytes:
        url = f"object/{quote(self._bucket)}/{quote(document.storage_path)}"
        try:
            async with self._client.stream("GET", url) as response:
                if response.status_code == 404:
                    raise DocumentSourceError("Document file was not found in storage.")
                if response.is_error:
                    raise DocumentSourceError(
                        f"Storage returned HTTP {response.status_code} for the document."
                    )
                data = bytearray()
                async for part in response.aiter_bytes():
                    data.extend(part)
                    if len(data) > MAX_DOCUMENT_BYTES:
                        raise DocumentSourceError("Document is larger than the 20 MB limit.")
                return bytes(data)
        except httpx.RequestError as exc:
            raise DocumentSourceError("Storage could not be reached.") from exc

    async def aclose(self) -> None:
        await self._client.aclose()
