"""add_content_format_tier_to_universe_items

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-11-29 13:05:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = 'e5f6a7b8c9d0'
down_revision: Union[str, Sequence[str], None] = 'd4e5f6a7b8c9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = insp.get_table_names()

    if 'universe_items' in tables:
        cols = {c['name'] for c in insp.get_columns('universe_items')}
        if 'content_format' not in cols:
            op.add_column('universe_items', sa.Column('content_format', sa.String(), nullable=True))
        if 'content_tier' not in cols:
            op.add_column('universe_items', sa.Column('content_tier', sa.String(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = insp.get_table_names()

    if 'universe_items' in tables:
        cols = {c['name'] for c in insp.get_columns('universe_items')}
        if 'content_tier' in cols:
            op.drop_column('universe_items', 'content_tier')
        if 'content_format' in cols:
            op.drop_column('universe_items', 'content_format')
