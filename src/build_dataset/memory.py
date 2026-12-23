"""memory.py -- decides how much RAM a build may use.

The builds run on a workstation that is also doing other things, and a kernel OOM kill picks
its own victim. Two separate protections:

1. A BUDGET the build sizes itself against. `budget_gb()` = MemAvailable minus a reserve
   for everything else on the machine; callers turn it into a chunk size.
2. A CEILING the kernel enforces. `apply_limit()` sets RLIMIT_DATA, which covers anonymous
   mmaps (essentially everything pandas/numpy/pyarrow allocate), so an overrun raises
   MemoryError inside this process and touches nothing else.

Both can be overridden from the environment (constants below).
"""

import ctypes
import gc
import os
import resource

# Left for the rest of the machine: enough for an editor, browser and language server.
DEFAULT_RESERVE_GB = 4.0

# When MemAvailable can't be read (non-Linux). Guessing low costs some compression;
# guessing high costs an OOM.
FALLBACK_AVAILABLE_GB = 4.0

# Peak working set of one ticker through merge + Pass 1, measured on BR as VmData
# (24.1 MB/ticker, 5.7 kB/row; BR averages ~4,600 rows per ticker) and rounded up.
#
# VmData, not RSS, because that is what RLIMIT_DATA caps. It runs ~1.9x peak RSS: large
# arrays live in anonymous mmaps, which count in full whether or not each page is resident.
#
# Don't re-attempt without measuring: having features.py's per-ticker loops accumulate only
# their new columns gives identical output but a WORSE peak (31.1 vs 24.1 MB/ticker). The
# up-front sort copies the full frame, and assigning the column block forces a consolidation.
US_BYTES_PER_TICKER = 20_000_000
BR_BYTES_PER_TICKER = 28_000_000

# Held for the whole build whatever the chunk size, so it comes off the budget first. BR
# keeps prices, fundamentals, dividends and company_info in memory across batches: 2.4 GiB
# of VmData (only ~0.6 GiB resident). US loads each batch from disk
# (build_us_dataset._load_batch_from_disk) and keeps only small reference tables; its value
# is an estimate, not a measurement.
BR_BASELINE_BYTES = 2_600_000_000
US_BASELINE_BYTES = 500_000_000

# chunk_size is also the parquet row-group size. Tiny row groups reset dictionary/RLE
# encoding and wreck compression (~4% size reduction at 25 tickers/batch vs ~75% for one
# row group), so below MIN_CHUNK the answer is more RAM, not a 4x bigger file.
MIN_CHUNK = 25
MAX_CHUNK = 500

ENV_BUDGET = "BUILD_MEM_BUDGET_GB"    # hard override of the computed budget
ENV_RESERVE = "BUILD_MEM_RESERVE_GB"  # how much to leave for the rest of the machine
ENV_NO_LIMIT = "BUILD_MEM_NO_RLIMIT"  # set to disable the RLIMIT_DATA ceiling

GB = 1024 ** 3


# If VmData ratchets up across passes: glibc raises its mmap threshold (up to 32MB) the first
# time it frees an mmap'd block, so later arrays come from the heap arena, where malloc_trim
# lowers RSS but not VmData. `MALLOC_MMAP_THRESHOLD_=131072 python -m ...` pins it.


def vmdata_gb():
    """Current VmData in GiB: data segment + anonymous mappings, what RLIMIT_DATA caps."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmData:"):
                    return int(line.split()[1]) / (1024 ** 2)  # kB -> GiB
    except OSError:
        pass
    return 0.0


def reclaim():
    """gc.collect() + malloc_trim(0). glibc keeps freed arenas, so RSS tracks the high-water
    mark; call this after each loop iteration that frees a multi-hundred-MB frame, or RSS
    ratchets up until the process dies. No-op on non-glibc platforms.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    # VmData, because that is what the rlimit measures; malloc_trim barely moves it.
    print(f"[mem] VmData {vmdata_gb():.2f} GiB")


def available_gb():
    """Memory the kernel believes is claimable now. MemAvailable, not MemFree: MemFree
    ignores the reclaimable page cache and reads near zero on any machine up for a while.
    """
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)  # kB -> GiB
    except OSError:
        pass
    return FALLBACK_AVAILABLE_GB


def budget_gb():
    """GiB this build may use. Floored so MIN_CHUNK stays viable: on a machine that loaded,
    a clear MemoryError beats grinding through swap."""
    override = os.environ.get(ENV_BUDGET)
    if override:
        return float(override)

    reserve = float(os.environ.get(ENV_RESERVE, DEFAULT_RESERVE_GB))
    return max(available_gb() - reserve, 1.5)


def chunk_size_for(bytes_per_ticker, budget=None, baseline_bytes=0):
    """Tickers per Pass-1 batch that fit the budget, clamped to a row-group size that still
    compresses. `baseline_bytes` is the build's fixed resident cost, subtracted first.
    """
    budget = budget_gb() if budget is None else budget
    spendable = budget * GB - baseline_bytes
    n = int(spendable // bytes_per_ticker)
    return max(MIN_CHUNK, min(MAX_CHUNK, n))


def apply_limit(budget=None):
    """Cap this process's allocations so an overrun never reaches the kernel OOM killer.
    Returns the cap in GiB, or None if not applied. The cap sits above the budget so that
    ordinary transient spikes don't fail the build.
    """
    if os.environ.get(ENV_NO_LIMIT):
        return None

    budget = budget_gb() if budget is None else budget
    cap = budget * 1.25
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        limit = int(cap * GB)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))
    except (ValueError, OSError, AttributeError):
        return None  # non-Linux, or a hard limit already below what we asked
    return cap


def report(label, bytes_per_ticker, baseline_bytes=0, n_tickers=None):
    """Apply the limit and print what was decided. Returns the chunk size."""
    budget = budget_gb()
    chunk = chunk_size_for(bytes_per_ticker, budget, baseline_bytes)
    cap = apply_limit(budget)
    peak = (baseline_bytes + chunk * bytes_per_ticker) / GB

    print()
    print("=" * 80)
    print(f"MEMORY BUDGET ({label})")
    print("=" * 80)
    print(f"Available:   {available_gb():.1f} GiB")
    print(f"Budget:      {budget:.1f} GiB  (reserved for the rest of the machine: "
          f"{os.environ.get(ENV_RESERVE, DEFAULT_RESERVE_GB)} GiB — "
          f"override with {ENV_RESERVE} / {ENV_BUDGET})")
    print(f"Baseline:    {baseline_bytes / GB:.1f} GiB resident for the whole build")
    print(f"Hard cap:    {f'{cap:.1f} GiB (RLIMIT_DATA)' if cap else 'not applied'}")
    n_batches = f", {-(-n_tickers // chunk)} batches for {n_tickers} tickers" if n_tickers else ""
    print(f"chunk_size:  {chunk} tickers/batch{n_batches}")
    print(f"Est. peak:   {peak:.1f} GiB  (baseline + chunk x "
          f"{bytes_per_ticker / 1e6:.0f}MB/ticker)")

    # Fail here, not 20 minutes into Pass 1. Only reachable through the MIN_CHUNK clamp:
    # above that floor chunk_size_for fits the budget by construction.
    if cap and peak > cap:
        raise MemoryError(
            f"{label}: projected peak {peak:.1f} GiB exceeds the {cap:.1f} GiB hard cap "
            f"even at the minimum batch size ({MIN_CHUNK} tickers).\n"
            f"  Free memory: {available_gb():.1f} GiB available, "
            f"{baseline_bytes / GB:.1f} GiB of that goes to inputs the build holds throughout.\n"
            f"  Fixes: close something, or lower the reserve "
            f"({ENV_RESERVE}=2 python -m ...), or set {ENV_BUDGET} explicitly, "
            f"or drop the ceiling with {ENV_NO_LIMIT}=1 (risks a kernel OOM kill)."
        )
    return chunk


def demo():
    """Self-check: the knobs actually move the numbers, and the clamps hold."""
    assert available_gb() > 0

    os.environ[ENV_BUDGET] = "8"
    assert abs(budget_gb() - 8.0) < 1e-9
    # 8 GiB / 20MB per ticker = ~429, inside [25, 500]
    assert chunk_size_for(US_BYTES_PER_TICKER) == int(8 * GB // US_BYTES_PER_TICKER)
    # A tiny budget clamps up to MIN_CHUNK rather than producing a 1-ticker row group
    os.environ[ENV_BUDGET] = "0.1"
    assert chunk_size_for(US_BYTES_PER_TICKER) == MIN_CHUNK
    # A huge budget clamps down to MAX_CHUNK
    os.environ[ENV_BUDGET] = "1000"
    assert chunk_size_for(BR_BYTES_PER_TICKER) == MAX_CHUNK
    del os.environ[ENV_BUDGET]

    # Reserve is honoured
    os.environ[ENV_RESERVE] = "0"
    unreserved = budget_gb()
    os.environ[ENV_RESERVE] = "2"
    assert budget_gb() < unreserved
    del os.environ[ENV_RESERVE]

    # baseline_bytes comes off the top: the same budget buys strictly fewer tickers
    free = chunk_size_for(BR_BYTES_PER_TICKER, budget=4.0)
    withbase = chunk_size_for(BR_BYTES_PER_TICKER, budget=4.0, baseline_bytes=BR_BASELINE_BYTES)
    assert withbase < free, (free, withbase)
    assert withbase == int((4.0 * GB - BR_BASELINE_BYTES) // BR_BYTES_PER_TICKER)

    # projected peak must stay under the cap apply_limit() installs for the same budget
    for budget in (2.0, 4.0, 6.0, 8.0):
        chunk = chunk_size_for(BR_BYTES_PER_TICKER, budget, BR_BASELINE_BYTES)
        peak = (BR_BASELINE_BYTES + chunk * BR_BYTES_PER_TICKER) / GB
        # MIN_CHUNK can force an overrun on a tiny budget; report() raises on that
        if chunk > MIN_CHUNK:
            assert peak <= budget * 1.25, (budget, chunk, peak)

    print("memory.py self-check OK")


if __name__ == "__main__":
    demo()
