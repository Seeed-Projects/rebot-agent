"""Hardware resource lock manager preventing motion conflicts and deadlocks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from rebot_agent.skills.sdk import HardwareResource


class ResourceLockManager:
    """Manages exclusive hardware locks (ARM_MOTION, GRIPPER) and shared read access."""

    def __init__(self) -> None:
        self._locks: dict[HardwareResource, asyncio.Lock] = {
            res: asyncio.Lock() for res in HardwareResource
        }
        self._holders: dict[HardwareResource, str | None] = {res: None for res in HardwareResource}

    def snapshot(self) -> dict[str, str | None]:
        return {res.value: holder for res, holder in self._holders.items()}

    @asynccontextmanager
    async def acquire(
        self,
        resources: list[HardwareResource],
        *,
        owner: str,
        concurrent_allowed: bool = False,
    ) -> AsyncIterator[None]:
        # Shared concurrent read-only sensors (e.g., RGB-D camera when concurrent_allowed=True)
        # do not block each other; physical actuators always acquire exclusive locks.
        to_acquire: list[HardwareResource] = []
        for res in sorted(set(resources), key=lambda r: r.value):
            if concurrent_allowed and res == HardwareResource.RGBD_CAMERA:
                continue
            to_acquire.append(res)

        acquired: list[HardwareResource] = []
        try:
            for res in to_acquire:
                await self._locks[res].acquire()
                self._holders[res] = owner
                acquired.append(res)
            yield
        finally:
            for res in reversed(acquired):
                self._holders[res] = None
                self._locks[res].release()
