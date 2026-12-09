"""One asyncio event loop for the concurrent work of a controller process.

The video appearance stage runs all its concurrent work here: the keyframe-view prefetch during agent decisions
(video_input/prefetch.py), the texture keyframe-group lanes, keyframe views and scorer processes
(video_input/appearance.py). The loop lives in one daemon thread for the process; synchronous code hands it a
coroutine with run(). Blocking steps (owned Blender and scorer processes, file receipts) run with blocking(), each
in a daemon thread of its own in the context (contextvars) of the coroutine that starts it. A step is never
abandoned while the process lives: a cancelled coroutine first waits for the step it is running to end. The
process exits without waiting for steps, and the processes they own die with it (owned_process).
"""
import asyncio
import contextvars
import threading

_loop = None
_start = threading.Lock()


def loop():
    """The process's job loop, started on first use."""
    global _loop
    with _start:
        if _loop is None:
            new = asyncio.new_event_loop()
            threading.Thread(target=new.run_forever, name='aha3d-jobs', daemon=True).start()
            _loop = new
    return _loop


def run(coroutine):
    """Run COROUTINE on the job loop in the caller's context and return its result. The caller (any thread but
    the loop's) waits; when the caller is interrupted, the coroutine is cancelled and the interruption raised."""
    target = loop()
    try:
        inside = asyncio.get_running_loop() is target
    except RuntimeError:
        inside = False
    if inside:
        coroutine.close()
        raise RuntimeError('jobs.run() on the job loop itself: await the coroutine instead')
    future = asyncio.run_coroutine_threadsafe(_in_context(contextvars.copy_context(), coroutine), target)
    try:
        return future.result()
    except BaseException:
        future.cancel()
        raise


async def _in_context(context, coroutine):
    return await asyncio.get_running_loop().create_task(coroutine, context=context)


async def blocking(function, *args):
    """FUNCTION(*ARGS) in a daemon thread, in the current context. When the awaiting coroutine is cancelled, the
    step still runs to its end (it cannot be interrupted from here) before the cancellation goes on."""
    current = asyncio.get_running_loop()
    step = current.create_future()
    context = contextvars.copy_context()

    def target():
        try:
            result, error = context.run(function, *args), None
        except BaseException as exc:
            # Only the main thread gets interrupts; anything else a step raises is its error, never the loop's.
            result, error = None, exc if isinstance(exc, Exception) else RuntimeError('%s: %s' % (type(exc).__name__, exc))
        current.call_soon_threadsafe(_settle, step, result, error)
    threading.Thread(target=target, name='aha3d-job', daemon=True).start()
    try:
        return await asyncio.shield(step)
    except asyncio.CancelledError:
        await asyncio.wait([step])
        if not step.cancelled():
            step.exception()  # retrieved: the cancellation is what goes on
        raise


def _settle(future, result, error):
    if not future.done():
        future.set_result(result) if error is None else future.set_exception(error)


async def all_of(*coroutines):
    """The results of COROUTINES, run together in one task group. The first error cancels the others (each
    waits for the blocking step it is running) and is raised itself, not wrapped in an exception group."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(c) for c in coroutines]
    except BaseExceptionGroup as errors:
        first = errors
        while isinstance(first, BaseExceptionGroup):
            first = first.exceptions[0]
        raise first from None
    return [task.result() for task in tasks]


async def each(function, items, limit):
    """[FUNCTION(item) for item in ITEMS] as blocking steps, at most LIMIT at a time, started in order; errors as
    all_of, and no step starts after one failed."""
    places, failed = asyncio.Semaphore(max(1, limit)), []

    async def one(item):
        async with places:
            # A failed step frees its place before the task group cancels the waiting ones.
            if failed:
                raise asyncio.CancelledError
            try:
                return await blocking(function, item)
            except BaseException:
                failed.append(item)
                raise
    return await all_of(*map(one, items))
