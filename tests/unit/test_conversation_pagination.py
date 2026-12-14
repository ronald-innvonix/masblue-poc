"""Pagination, search, ownership, and message ordering checks."""

from typing import Any
from uuid import uuid4

from app.repositories.conversation_repo import ConversationRepository
from app.repositories.message_repo import MessageRepository


class _Rows:
    def __init__(self, rows: list[Any] | None = None, count: int = 0) -> None:
        self.rows = rows or []
        self.count = count

    def all(self) -> list[Any]:
        return self.rows

    def scalars(self) -> "_Rows":
        return self

    def scalar_one(self) -> int:
        return self.count


class _Session:
    def __init__(self, results: list[_Rows] | None = None) -> None:
        self.results = list(results or [])
        self.statements: list[Any] = []

    async def execute(self, statement: Any, *_args: Any, **_kwargs: Any) -> _Rows:
        self.statements.append(statement)
        return self.results.pop(0) if self.results else _Rows()


async def test_conversation_search_is_owner_scoped_and_paginated() -> None:
    session = _Session([_Rows(), _Rows(count=42)])
    repository = ConversationRepository(session)  # type: ignore[arg-type]

    rows, total = await repository.list_for_user(
        "current-user",
        offset=20,
        limit=20,
        search="100%_match",
    )

    page_statement = session.statements[0]
    search_values = page_statement.compile().params.values()
    assert rows == []
    assert total == 42
    assert "conversations.user_id" in str(page_statement)
    assert "EXISTS" in str(page_statement)
    assert any("100!%!_match" in str(value) for value in search_values)
    assert "LIMIT" in str(page_statement)
    assert "OFFSET" in str(page_statement)


async def test_message_page_returns_latest_messages_in_chronological_order() -> None:
    older = object()
    newer = object()
    session = _Session([_Rows([newer, older]), _Rows(count=55)])
    repository = MessageRepository(session)  # type: ignore[arg-type]

    messages, total = await repository.list_page_for_conversation(
        uuid4(),
        offset=0,
        limit=20,
    )

    assert messages == [older, newer]
    assert total == 55
    assert "DESC" in str(session.statements[0])
