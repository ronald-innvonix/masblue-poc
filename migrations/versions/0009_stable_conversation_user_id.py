"""Normalize conversation owners to verified public user UUIDs."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import context, op

from app.core.security import _decode_database_user_id

revision: str = "0009_stable_conversation_user_id"
down_revision: str | None = "0008_message_token_usage"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Rewrite old encrypted JWT subjects to the stable UUID they contain."""
    if context.is_offline_mode():
        raise RuntimeError(
            "This data migration needs a live database connection and AES_SECRET_KEY"
        )

    config = op.get_context().config
    if config is None:
        raise RuntimeError("Alembic configuration is unavailable")
    schema = config.attributes["db_schema"]
    aes_secret_key = config.attributes.get("aes_secret_key")
    connection = op.get_bind()
    owners = list(
        connection.execute(
            sa.text(f'SELECT DISTINCT user_id FROM "{schema}".conversations')
        ).scalars()
    )

    for stored_owner in owners:
        stable_owner = _decode_database_user_id(str(stored_owner), aes_secret_key)
        if stable_owner is None:
            raise RuntimeError(
                "Could not safely normalize every conversation owner. "
                "Verify AES_SECRET_KEY matches the management backend before retrying."
            )
        if stable_owner != stored_owner:
            connection.execute(
                sa.text(
                    f'UPDATE "{schema}".conversations '
                    "SET user_id = :stable_owner WHERE user_id = :stored_owner"
                ),
                {"stable_owner": stable_owner, "stored_owner": stored_owner},
            )


def downgrade() -> None:
    """Keep canonical UUID owners; randomized encrypted subjects are not reversible."""
