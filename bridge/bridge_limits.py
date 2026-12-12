"""Linux address-space budget for one bridge invocation, including its workers."""
from contextlib import contextmanager
import resource

MAX_BYTES = 48_000_000_000


def _limit(value):
    return MAX_BYTES if value == resource.RLIM_INFINITY else min(MAX_BYTES, value)


def cap_memory():
    """Set a hard ceiling before importing scientific libraries. Respect lower limits."""
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (_limit(soft), _limit(hard)))


@contextmanager
def share_memory(children):
    """Split the budget before fork/exec, keeping one share for the parent.

    RLIMIT_AS is per process. Children inherit the lowered soft limit. Restore
    the parent's limit only once all children have exited.
    """
    if children < 1:
        raise ValueError('at least one worker required')
    previous = resource.getrlimit(resource.RLIMIT_AS)
    share = _limit(previous[0]) // (children + 1)
    # Lowering RLIMIT_AS does not remove existing mappings.
    with open('/proc/self/statm') as stat:
        mapped = int(stat.read().split()[0]) * resource.getpagesize()
    if mapped >= share:
        raise MemoryError(f'{mapped} bytes already mapped, only {share} per process')
    resource.setrlimit(resource.RLIMIT_AS, (share, previous[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_AS, previous)
