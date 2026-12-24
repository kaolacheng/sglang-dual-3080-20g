"""Read-only SGLang hooks. No prompts, outputs or API keys cross this socket."""
import asyncio
import hashlib
import json
import os
import socket
import time
import weakref

SOCKET=os.path.expanduser('~/.local/state/qwen-monitor/events.sock')
_sock=None
_parents=weakref.WeakKeyDictionary()
_last={}
_leader=None

def tag(rid):
    return hashlib.blake2s(str(rid).encode(),digest_size=12).hexdigest()

def emit(rows):
    global _sock
    if not rows:return
    try:
        if _sock is None:
            _sock=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
            _sock.setblocking(False)
        _sock.sendto(json.dumps([time.monotonic(),rows],separators=(',',':')).encode(),SOCKET)
    except OSError:
        pass  # The dashboard can be stopped without slowing down the model.

def mapped(_result,manager,obj,request=None):
    try:
        task=asyncio.current_task()
        if request is not None:
            _parents[task]=request.headers.get('x-qmon-trace','')
        trace=_parents.get(task,'')
        if len(trace)==24:
            ids=obj.rid if isinstance(obj.rid,list) else [obj.rid]
            emit([['map',tag(rid),trace] for rid in ids])
    except Exception:
        pass

def primary():
    global _leader
    if _leader is None:
        from sglang.srt.runtime_context import get_parallel
        _leader=get_parallel().tp_rank==0
    return _leader

def queued(_result,scheduler,req,*args,**kwargs):
    try:
        if primary() and not req.finished():
            emit([['queue',tag(req.rid),len(req.origin_input_ids)]])
    except Exception:
        pass

def launch(scheduler,batch,*args,**kwargs):
    try:
        if not primary() or not batch.forward_mode.is_extend():return
        rows=[]
        for i,r in enumerate(batch.reqs):
            if r.output_ids:continue
            rows.append(['start',tag(r.rid),len(r.origin_input_ids),
                         int(batch.prefix_lens[i]),int(batch.extend_lens[i])])
        emit(rows)
    except Exception:
        pass

def processed(_result,scheduler,batch,*args,**kwargs):
    try:
        if not primary():return
        now=time.monotonic()
        pre=batch.forward_mode.is_extend()
        rows=[]
        for i,r in enumerate(batch.reqs):
            done=r.finished()
            if not (pre or done) and now-_last.get(r.rid,0)<.085:continue
            if done:_last.pop(r.rid,None)
            else:_last[r.rid]=now
            n=len(r.output_ids) if r.finished_len is None else r.finished_len
            end=int(batch.prefix_lens[i]+batch.extend_lens[i]) if pre else 0
            rows.append(['end' if done else 'step',tag(r.rid),len(r.origin_input_ids),end,n])
        if len(_last)>512:_last.clear()
        emit(rows)
    except Exception:
        pass

def register():
    from sglang.srt.plugins.hook_registry import HookRegistry,HookType
    base='sglang.srt.managers.'
    sched=base+'scheduler.Scheduler.'
    HookRegistry.register(base+'tokenizer_manager.TokenizerManager._init_req_state',mapped,HookType.AFTER)
    HookRegistry.register(sched+'_add_request_to_queue',queued,HookType.AFTER)
    HookRegistry.register(sched+'run_batch',launch,HookType.BEFORE)
    HookRegistry.register(sched+'process_batch_result',processed,HookType.AFTER)
