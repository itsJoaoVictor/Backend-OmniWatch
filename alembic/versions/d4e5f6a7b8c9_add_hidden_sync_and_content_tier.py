"""add_hidden_sync_and_content_tier

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-11-29 12:15:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = 'd4e5f6a7b8c9'
down_revision: Union[str, Sequence[str], None] = 'c3d4e5f6a7b8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = insp.get_table_names()

    if 'user_universe_ignored_items' in tables:
        cols = {c['name'] for c in insp.get_columns('user_universe_ignored_items')}
        if 'origin' not in cols:
            op.add_column(
                'user_universe_ignored_items',
                sa.Column('origin', sa.String(), nullable=False, server_default='universe'),
            )
        idxs = {i['name'] for i in insp.get_indexes('user_universe_ignored_items')}
        if 'ix_uuii_user_tmdb' not in idxs:
            op.create_index(
                'ix_uuii_user_tmdb',
                'user_universe_ignored_items',
                ['user_id', 'media_type', 'tmdb_id'],
            )

    if 'media' in tables:
        cols = {c['name'] for c in insp.get_columns('media')}
        if 'content_format' not in cols:
            op.add_column('media', sa.Column('content_format', sa.String(), nullable=True))
        if 'content_tier' not in cols:
            op.add_column('media', sa.Column('content_tier', sa.String(), nullable=True))
        idxs = {i['name'] for i in insp.get_indexes('media')}
        if 'ix_media_content_tier' not in idxs:
            op.create_index('ix_media_content_tier', 'media', ['content_tier'])


def downgrade() -> None:
    bind = op.get_bind()
    insp = sa.inspect(bind)
    tables = insp.get_table_names()

    if 'media' in tables:
        idxs = {i['name'] for i in insp.get_indexes('media')}
        if 'ix_media_content_tier' in idxs:
            op.drop_index('ix_media_content_tier', table_name='media')
        cols = {c['name'] for c in insp.get_columns('media')}
        if 'content_tier' in cols:
            op.drop_column('media', 'content_tier')
        if 'content_format' in cols:
            op.drop_column('media', 'content_format')

    if 'user_universe_ignored_items' in tables:
        idxs = {i['name'] for i in insp.get_indexes('user_universe_ignored_items')}
        if 'ix_uuii_user_tmdb' in idxs:
            op.drop_index('ix_uuii_user_tmdb', table_name='user_universe_ignored_items')
        cols = {c['name'] for c in insp.get_columns('user_universe_ignored_items')}
        if 'origin' in cols:
            op.drop_column('user_universe_ignored_items', 'origin')
