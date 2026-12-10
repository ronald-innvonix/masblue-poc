"""Verify manual ingestion route delegation and authentication wiring."""

from typing import Any
from uuid import uuid4

from app.api.deps import get_current_user
from app.api.v1.manuals import ingest_manual_json, router
from app.schemas.common import CurrentUser
from app.schemas.manual import ManualIngestRequest


class _FakeManualService:
    """Record ingestion calls without a database or LLM provider."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = 0
        self.document_id = uuid4()

    async def ingest_json(self, **kwargs: Any) -> tuple[Any, str]:
        self.calls.append(kwargs)
        return self.document_id, "ready"

    async def close(self) -> None:
        self.closed += 1


async def test_manual_json_route_calls_ingestion_service() -> None:
    """Verify structured manual payloads reach the service and close it."""
    fake = _FakeManualService()
    request = ManualIngestRequest(
        flow_key="policy-dashboard",
        product_type="home",
        title="Policy dashboard",
        module_content={"steps": ["Open the dashboard"]},
        version="1.0",
    )

    response = await ingest_manual_json(
        user=CurrentUser(user_id="super-admin", claims={}),
        payload=request,
        service=fake,  # type: ignore[arg-type]
    )

    assert response.document_id == fake.document_id
    assert fake.calls[0]["flow_key"] == "policy-dashboard"
    assert fake.calls[0]["user_id"] == "super-admin"
    assert fake.closed == 1


def test_manual_ingestion_routes_require_authenticated_user() -> None:
    """Verify both ingestion endpoints declare the bearer-auth dependency."""
    endpoint_routes = [route for route in router.routes if hasattr(route, "dependant")]
    assert len(endpoint_routes) == 2
    for route in endpoint_routes:
        assert any(
            dependency.call is get_current_user for dependency in route.dependant.dependencies
        )
