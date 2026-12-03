"""Timing of code sections: record_time() and record_region_start()/record_region_end() mark instants, and
print_recorded_times() prints the time between consecutive marks and its average over the last calls.

Depends only on numpy and the standard library, so that code outside adarl's environment (e.g. a simulator's own
python environment) can use it. adarl.utils.base_utils re-exports these functions.
"""
from __future__ import annotations

import sys
import time

import numpy as np

import adarl.utils.dbg.ggLog as ggLog

def _check_torch_compiling_noimport():
    
    # Only consult torch if it is already imported elsewhere, so this module stays torch-free.
    _torch = sys.modules.get("torch")
    return _torch is not None and _torch.compiler.is_compiling()

_disable_record_times = False
_t0 = time.monotonic()
_rec_times = []
_stats : dict[tuple[str,str], tuple[np.ndarray, int]]= {}
_statslen  = 10
_region_stack = [("root", _t0)]
def _record_time(name : str, t : float = None, is_region_end = False):
    """ Record the current time, associating it with a name.
        Time recorded with this functions can then be analyzed and pritned with print_recorded_times()."""
    if _disable_record_times:
        return
    if _check_torch_compiling_noimport():
        # Skip while under torch.compile tracing: recording is a Python side effect (list append + a
        # time.monotonic() call) that would graph-break the compiled function and pollute the records.
        return
    if t is None:
        t = time.monotonic()
    time_from_region_start = t-_region_stack[-1][1] if len(_region_stack)>0 else 0
    _rec_times.append((name, t-_t0, _region_stack[-1], len(_region_stack), time_from_region_start, is_region_end))

def record_time(name : str):
    """ Record the current time, associating it with a name.
        Time recorded with this functions can then be analyzed and pritned with print_recorded_times()."""
    # print(f"Recording time for '{name}'")
    _record_time(name)

def record_region_start(name : str):
    if _disable_record_times:
        return
    if _check_torch_compiling_noimport():
        # Skip while under torch.compile tracing: recording is a Python side effect (list append + a
        # time.monotonic() call) that would graph-break the compiled function and pollute the records.
        return
    region_start_time = time.monotonic()
    _region_stack.append((name, region_start_time))
    _record_time("begin:"+name, region_start_time)

def record_region_end(name : str):
    if _disable_record_times:
        return
    if _check_torch_compiling_noimport():
        # Skip while under torch.compile tracing: recording is a Python side effect (list append + a
        # time.monotonic() call) that would graph-break the compiled function and pollute the records.
        return
    current_region = _region_stack[-1][0]
    if name != current_region:
        raise RuntimeError(f"record_region_end(): trying to end region '{name}' but current region is '{current_region}'")
    _record_time("end:"+name, is_region_end = True)
    _region_stack.pop()

_doprint = False
def maybeprint(msg : str):
    if _doprint:
        print(msg)

disable_clear_recorded_times = False
def set_disable_clear_recorded_times(disable : bool):
    global disable_clear_recorded_times
    disable_clear_recorded_times = disable
    
def clear_recorded_times():
    global _rec_times
    global _t0
    if not disable_clear_recorded_times:
        _rec_times = []
        _t0 = time.monotonic()
        _region_stack[0] = ("root",_t0)

def recorded_times() -> list[tuple[str, float]]:
    """The times recorded since the last clear_recorded_times(), as (name, seconds since that clear)."""
    return [(r[0], r[1]) for r in _rec_times]

def set_recorded_times_stats_len(statslen : int):
    global _statslen
    _statslen = statslen

def print_recorded_times(title : str | None = None, clear : bool = True):
    msg = "\n"
    if title is not None:
        msg += f"Timing for {title}:\n"
    msg+=f" Time (ns)  :      dt     :    avg dt   : sinceregion : Name\n"
    tot_dt = 0.0
    tot_avg_dt = 0.0
    strwidth = 12
    for i in range(0, len(_rec_times)):
        t = _rec_times[i][1]
        pt = _rec_times[i-1][1] if i>0 else t
        n = _rec_times[i][0]
        pn = _rec_times[i-1][0] if i>0 else ""

        if i>0:
            dt = t-pt
            k = (pn, n)
            if k not in _stats:
                hist,count = (np.array([dt]*_statslen),1)
            else:
                hist, count = _stats[k]
                hist[count % _statslen] = dt
                count += 1
            _stats[k] = (hist, count)
            avg_dt = _stats[k][0][:min(_statslen,count)].mean()
            avg_dt_str = f"{int(avg_dt*1e9): {strwidth}_d}"
            dt_str = f"{int(dt*1e9): {strwidth}_d}"
            tot_dt += dt
            tot_avg_dt += float(avg_dt)
        else:
            dt_str =     " "*(strwidth-3)+"nan"
            avg_dt_str = " "*(strwidth-3)+"nan"
        region_depth = _rec_times[i][3]-1
        time_from_region_start_str = f"{int(_rec_times[i][4]*1e9): {strwidth}_d}"
        tfromstart_str = f"{int(_rec_times[i][1]*1e9): {strwidth}_d}"
        is_region_end = _rec_times[i][5]
        if is_region_end:
            time_from_region_start_str = f"\033[1m{time_from_region_start_str}\033[0m" # Bold text
        msg+=f"{tfromstart_str} : {dt_str} : {avg_dt_str} : {time_from_region_start_str} : {"· "*region_depth+n}\n"
    msg+=f"       Total : {int(tot_dt*1e9): {strwidth}_d} : {int(tot_avg_dt*1e9): {strwidth}_d} : \n"
    ggLog.info(msg)
    if clear:
        clear_recorded_times()
