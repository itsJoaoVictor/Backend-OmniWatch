"""
Backfill idempotente em lotes para popular Media.content_format e Media.content_tier.
Utiliza keyset pagination por id (sem OFFSET) e atualização em massa por lote.
"""
import asyncio
import sys
from typing import Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from sqlalchemy import select, case, update
from app.core.database import AsyncSessionLocal
from app.media.models import Media
from app.recommendation.content_tier import classify_content

BATCH_SIZE = 1000


async def backfill_content_tiers(batch_size: int = BATCH_SIZE) -> int:
    total_updated = 0
    last_id: Optional[object] = None

    async with AsyncSessionLocal() as db:
        while True:
            stmt = select(Media).where(Media.content_tier.is_(None)).order_by(Media.id).limit(batch_size)
            if last_id is not None:
                stmt = stmt.where(Media.id > last_id)

            res = await db.execute(stmt)
            batch = list(res.scalars().all())
            if not batch:
                break

            last_id = batch[-1].id
            format_cases = {}
            tier_cases = {}
            batch_ids = []
            for m in batch:
                fmt, tier = classify_content(m)
                format_cases[m.id] = fmt
                tier_cases[m.id] = tier
                batch_ids.append(m.id)

            await db.execute(
                update(Media)
                .where(Media.id.in_(batch_ids))
                .values(
                    content_format=case(format_cases, value=Media.id),
                    content_tier=case(tier_cases, value=Media.id),
                )
            )
            await db.commit()
            total_updated += len(batch)
            print(f"[BACKFILL] Lote atualizado: +{len(batch)} (total={total_updated})")

    print(f"[BACKFILL] Concluído! Total de obras classificadas: {total_updated}")
    return total_updated


if __name__ == "__main__":
    asyncio.run(backfill_content_tiers())
