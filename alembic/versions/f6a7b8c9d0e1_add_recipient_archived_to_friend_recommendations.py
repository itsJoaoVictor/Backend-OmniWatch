"""add_recipient_archived_to_friend_recommendations

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-11-29 21:43:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = 'f6a7b8c9d0e1'
down_revision: Union[str, Sequence[str], None] = 'e5f6a7b8c9d0'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = insp.get_table_names()

    if 'friend_recommendations' in tables:
        cols = {c['name'] for c in insp.get_columns('friend_recommendations')}
        if 'recipient_archived' not in cols:
            op.add_column(
                'friend_recommendations',
                sa.Column('recipient_archived', sa.Boolean(), server_default='false', nullable=False),
            )


def downgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = insp.get_table_names()

    if 'friend_recommendations' in tables:
        cols = {c['name'] for c in insp.get_columns('friend_recommendations')}
        if 'recipient_archived' in cols:
            op.drop_column('friend_recommendations', 'recipient_archived')
