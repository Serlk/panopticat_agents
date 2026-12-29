"""One bounded priority queue over the existing hardware lease. No detached inference."""

import asyncio
import contextvars
import time
from dataclasses import dataclass, field

from . import lab_workloads, warm_encoder
from .policy import require

LIMIT = 12
INTERACTIVE_RESERVE = 2
# Two native groups of eight. Only shadow work opts in to a second cold
# activation. Never split interactive queries or an evaluation protocol.
SHADOW_QUANTUM = 16


@dataclass(eq=False)
class Request:
    priority: int
    scope: object
    rows: list
    response: asyncio.Future
    guard: object
    tally: dict | None
    before_send: object = None
    sliceable: bool = False
    join_key: bytes | None = None
    subscribers: int = 1
    delivered: bool = False
    partial: list = field(default_factory=list)
    batch: asyncio.Task | None = None
    context: contextvars.Context = field(default_factory=contextvars.copy_context)


async def run_batch(e, group, session=None):
    from . import atlas, embedding_profiles, memory

    async def cold(inputs):
        # The socket can still be waiting for connect() when access changes.
        # Distinguish an attempted write from a local validation/guard failure.
        checking = False

        def recheck():
            nonlocal checking
            checking = True
            for req in valid:
                require(not req.response.done(), "request cancelled")
                if req.before_send:
                    req.context.run(req.before_send)
            checking = False

        state = lab_workloads.DEVICE.get()
        if any(req.before_send for req in valid):
            require(state is not None, "missing hardware lease")
            state["before_send"] = recheck
        try:
            result = await memory.embed(inputs)
        except lab_workloads.Busy:
            raise
        except atlas.ERRORS as exc:
            if not checking and (
                isinstance(exc, OSError) or (state and state.get("dispatched"))
            ):
                e.rag_encoder_retry = time.monotonic() + 60
            raise
        if valid[0].priority == 0:
            atlas.interactive(e)
        return result

    async def compute(inputs):
        now = time.monotonic()
        for req in valid:
            if req.tally is not None and "ready" in req.tally:
                req.tally["waits"].append(round(1000 * (now - req.tally["ready"]), 2))
        if session is None:
            return await lab_workloads.accelerated(e, cold, inputs)
        require(not any(req.before_send for req in valid), "cold batch required")
        started = time.monotonic()
        result = await session.backend.embed_batch(
            inputs, space=embedding_profiles.SPACE
        )
        if valid[0].priority == 0:
            atlas.interactive(e)
        warm_encoder.observe(e, group[0].scope[0], session, started)
        return result

    try:
        # Validate each request after queueing, before sending any text.
        valid = []
        for req in group:
            if req.response.cancelled():
                continue
            try:
                if req.guard:
                    await asyncio.create_task(req.guard(), context=req.context)
            except Exception as exc:  # noqa: BLE001 - forward only to the same requester
                if not req.response.done():
                    req.response.set_exception(exc)
            else:
                valid.append(req)
        valid = [r for r in valid if not r.response.done()]
        if not valid:
            return
        # No client has submitted any text yet. If an interactive request
        # arrived during an async guard, requeue the background group as-is.
        if valid[0].priority == 2 and any(
            r.priority < 2 and r.batch is None and not r.response.done()
            for r in e.semantic_queue
        ):
            for req in valid:
                req.batch = None
            return
        if len(valid) == 1 and valid[0].sliceable:
            req = valid[0]
            start = len(req.partial)
            chunk = req.rows[start : start + SHADOW_QUANTUM]
            vectors = await compute(chunk)
            require(len(vectors) == len(chunk), "incomplete background batch")
            req.partial.extend(vectors)
            if req.tally is not None and "ready" in req.tally:
                req.tally["confirmed"] = len(req.partial)
                req.tally["ready"] = time.monotonic()
            if not req.response.done():
                if len(req.partial) == len(req.rows):
                    req.response.set_result(req.partial)
                else:
                    # Keep our admission slot and FIFO position, but relinquish
                    # the device. pump() re-runs both guards before continuing.
                    req.batch = None
            return True
        inputs = [row for r in valid for row in r.rows]
        if len(valid) > 1:
            unique = {}
            for req in valid:
                before = len(unique)
                unique.update({(r["task"], r["text"]): r for r in req.rows})
                if req.tally is not None:
                    req.tally["shared"] = len(req.rows) - (len(unique) - before)
            vectors = await compute(list(unique.values()))
            lookup = dict(zip(unique, vectors, strict=True))
            vectors = [lookup[r["task"], r["text"]] for r in inputs]
        else:
            vectors = await compute(inputs)
        offset = 0
        for req in valid:
            if not req.response.done():
                req.response.set_result(
                    vectors
                    if len(valid) == 1
                    else vectors[offset : offset + len(req.rows)]
                )
            offset += len(req.rows)
        return True
    except asyncio.CancelledError:
        for req in group:
            req.response.cancel()
        raise
    except Exception as exc:  # noqa: BLE001 - deliver a backend error to every waiting caller
        for req in group:
            if not req.response.done():
                req.response.set_exception(exc)


def next_group(e):
    pending = [r for r in e.semantic_queue if r.batch is None and not r.response.done()]
    if not pending:
        return
    first = min(pending, key=lambda r: r.priority)
    group = [first]
    size = len(first.rows)
    limit = SHADOW_QUANTUM if first.sliceable else 32
    if first.scope is not None and not first.partial:
        for r in pending:
            if (
                r is not first
                and r.scope == first.scope
                and r.priority == first.priority
                and r.sliceable == first.sliceable
                and not r.partial
                and size + len(r.rows) <= limit
            ):
                group.append(r)
                size += len(r.rows)
    return group


async def serve(e, first):
    group = first

    async def run(_):
        nonlocal group
        async with warm_encoder.open_session(e) as session:
            while not e.closing:
                if not await run_batch(e, group, session):
                    return
                # No completed request can cancel the warm owner from here.
                for req in group:
                    req.batch = None
                ready = time.monotonic()
                idle_until = min(session.until, ready + e.cfg.npu_warm_seconds)
                while (
                    session.count < 8
                    and time.monotonic() < idle_until
                    and warm_encoder.admitted(e)
                ):
                    idle_until = min(idle_until, ready + e.cfg.npu_warm_seconds)
                    if time.monotonic() >= idle_until:
                        return
                    e.semantic_wake.clear()
                    next_requests = next_group(e)
                    if next_requests:
                        if next_requests[0].scope != first[0].scope or not all(
                            warm_encoder.eligible(e, r) for r in next_requests
                        ):
                            return
                        group = next_requests
                        for r in group:
                            r.batch = asyncio.current_task()
                        break
                    try:
                        async with asyncio.timeout(
                            min(0.5, idle_until - time.monotonic())
                        ):
                            await e.semantic_wake.wait()
                    except TimeoutError:
                        continue
                else:
                    return

    try:
        if all(warm_encoder.eligible(e, req) for req in group):
            await lab_workloads.accelerated(e, run, None)
        else:
            await run_batch(e, group)
    except Exception as exc:  # noqa: BLE001 - handle an unavailable device or missing release receipt
        for req in group:
            if not req.response.done():
                req.response.set_exception(exc)


def pump(e):
    if e.closing:
        return
    if e.semantic_running:
        e.semantic_wake.set()
        return
    group = next_group(e)
    if not group:
        return
    e.semantic_running = True
    e.semantic_wake = asyncio.Event()
    task = asyncio.create_task(serve(e, group))
    e.semantic_owner = task
    for req in group:
        req.batch = task

    def done(_):
        e.semantic_running = False
        e.semantic_owner = None
        for req in e.semantic_queue:
            if req.batch is task and not req.response.done():
                req.response.cancel()
        pump(e)

    task.add_done_callback(done)


async def close(e):
    """Stop admitting, cancel waiters, and drain the holder before DB teardown."""
    for req in getattr(e, "semantic_queue", ()):
        if not req.response.done():
            req.response.cancel()
    owner = getattr(e, "semantic_owner", None)
    if owner is not None:
        e.semantic_wake.set()
        try:
            async with asyncio.timeout(7):
                await asyncio.shield(owner)
        except (TimeoutError, asyncio.CancelledError):
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)


async def execute(
    e,
    rows,
    *,
    scope=None,
    priority=1,
    guard=None,
    tally=None,
    before_send=None,
    sliceable=False,
    join_key=None,
):
    """Batch only within a single authorization snapshot. No cross-project coalescing."""
    require(
        not e.closing
        and 0 < len(rows) <= 32
        and priority in (0, 1, 2)
        and (not sliceable or (priority == 2 and guard is not None)),
        "invalid batch",
    )
    if not hasattr(e, "semantic_queue"):
        e.semantic_queue = []
        e.semantic_running = False
    q = e.semantic_queue
    # Capacity is shared. Only foreground requests can take the last two slots.
    capacity = LIMIT if priority == 0 else max(1, LIMIT - INTERACTIVE_RESERVE)
    if sum(r.subscribers for r in q) >= capacity:
        if tally is not None:
            tally["refused"] = True
        raise lab_workloads.Busy()
    loop = asyncio.get_running_loop()
    # Exact, interactive MCP requests can subscribe even after dispatch. The
    # device guard belongs to the immutable common snapshot. Delivery checks
    # and response construction always run in each caller's own context.
    req = None
    if join_key is not None:
        require(
            type(join_key) is bytes
            and len(join_key) == 32
            and priority == 0
            and scope is None
            and guard is not None
            and before_send is not None
            and not sliceable
            and tally is not None,
            "invalid subscription",
        )
        req = next(
            (
                r
                for r in q
                if r.join_key == join_key
                and not r.response.cancelled()
                and r.rows == rows
            ),
            None,
        )
    if req is None:
        req = Request(
            priority,
            scope,
            rows,
            loop.create_future(),
            guard,
            tally,
            before_send,
            sliceable,
            join_key,
        )
        q.append(req)
        loop.call_soon(pump, e)
    else:
        req.subscribers += 1
    try:
        if join_key is None:
            return await req.response
        vectors = await asyncio.shield(req.response)
        tally["joined"] = req.delivered
        req.delivered = True
        return list(vectors)
    finally:
        req.subscribers -= 1
        if not req.subscribers:
            await release(e, q, req)


async def release(e, q, req):
    q.remove(req)
    if not req.response.done():
        req.response.cancel()
    elif not req.response.cancelled():
        # The last waiter may have timed out at the same instant as a failure.
        req.response.exception()
    if (
        not e.closing
        and req.response.cancelled()
        and req.batch is not None
        and not req.batch.done()
        and not any(r.batch is req.batch and not r.response.done() for r in q)
    ):
        req.batch.cancel()
        await asyncio.gather(req.batch, return_exceptions=True)
