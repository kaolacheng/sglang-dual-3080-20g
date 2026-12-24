"""Correlate an HTTP call with its scheduler sequences, without retaining content."""
import asyncio
import collections
import json
import secrets
import socket
import time

class Sequence:
    def __init__(self, number, started):
        self.number=number
        self.start=started
        self.phase='pending'
        self.total=self.read=self.cache=self.output=0
        self.pre_start=self.first=self.last=None
        self.pre_rate=None
        self.points=collections.deque(maxlen=32)

    def event(self,t,kind,values):
        if self.phase=='done':return
        self.total=values[0]
        if kind=='queue':
            self.phase='queue'
            return
        if kind=='start':
            if self.pre_start is None:
                self.pre_start=t
                self.cache=min(self.total,values[1])
                self.read=self.cache
            self.phase='prefill'
            return
        end,n=values[1:]
        if end:
            self.read=min(self.total,max(end,self.read))
            if self.pre_start is not None and t>self.pre_start:
                self.pre_rate=(self.read-self.cache)/(t-self.pre_start)
        if n>0:
            if self.first is None:self.first=t
            self.output=n
            self.phase='decode'
            self.points.append((t,n))
            while len(self.points)>2 and self.points[1][0]<t-1.25:self.points.popleft()
        elif end:self.phase='prefill'
        self.last=t
        if kind=='end':self.phase='done'

    def view(self,now):
        rate=None
        if len(self.points)>=2:
            t0,n0=self.points[0]
            t1,n1=self.points[-1]
            if t1>t0:rate=(n1-n0)/(t1-t0)
            if self.phase=='decode' and now-t1>1.5:rate=0
        return dict(id=self.number,phase=self.phase,elapsed=round(now-self.start,2),
                    prompt=self.total,read=self.read,cached=self.cache,output=self.output,
                    prefill=round(self.pre_rate,1) if self.pre_rate is not None else None,
                    decode=round(rate,1) if rate is not None else None)

class Live(asyncio.DatagramProtocol):
    def __init__(self):
        self.calls={}
        self.routes={}
        self.recent=collections.deque(maxlen=32)
        self.counter=0
        self.last_event=0
        self.last_count=0
        self.peak=collections.deque(maxlen=2048)

    async def bind(self,path):
        path.unlink(missing_ok=True)
        sock=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        sock.bind(str(path))
        path.chmod(0o600)
        sock.setblocking(False)
        self.transport,_=await asyncio.get_running_loop().create_datagram_endpoint(lambda:self,sock=sock)

    def begin(self,key):
        trace=secrets.token_hex(12)
        self.counter+=1
        self.calls[trace]=(key,time.monotonic(),self.counter,{})
        return trace

    def finish(self,trace):
        key,start,number,seqs=self.calls.pop(trace)
        self.routes={rid:owner for rid,owner in self.routes.items() if owner!=trace}
        now=time.monotonic()
        for rid,seq in seqs.items():
            if seq.phase=='done' and (seq.output or seq.read):
                self.recent.appendleft((key,now,seq.view(seq.last or now)))
        self.record_peak(now)

    def datagram_received(self,data,addr):
        try:
            t,events=json.loads(data)
            for event in events:
                kind,rid,*values=event
                if kind=='map':
                    if values[0] in self.calls:self.routes[rid]=values[0]
                    continue
                trace=self.routes.get(rid)
                if trace not in self.calls:continue
                key,start,number,seqs=self.calls[trace]
                if rid not in seqs:
                    seqs[rid]=Sequence(str(number)+('.'+str(len(seqs)+1) if seqs else ''),start)
                seqs[rid].event(t,kind,values)
                self.last_event=t
            self.record_peak(t)
        except (TypeError,ValueError,IndexError,KeyError):
            return

    def record_peak(self,t):
        count=sum(seq.phase in ('prefill','decode') for _,_,_,seqs in self.calls.values() for seq in seqs.values())
        if self.last_count!=count:
            self.peak.append((t,max(self.last_count,count)))
            self.last_count=count

    def snapshot(self,labels,display_name):
        now=time.monotonic()
        rows={k:dict(name=display_name(k),active=0,running=0,queued=0,streams=[],recent=[]) for k in labels}
        for key,start,number,seqs in self.calls.values():
            row=rows[key]
            row['active']+=1
            streams=[s.view(now) for s in seqs.values() if s.phase!='done']
            if not streams:
                pending=Sequence(str(number),start)
                if seqs:pending.phase='sending'
                streams=[pending.view(now)]
            for item in streams:
                row['running']+=item['phase'] in ('prefill','decode')
                row['queued']+=item['phase']=='queue'
            row['streams'].extend(streams)
        for key,t,seq in self.recent:
            if now-t<60 and len(rows[key]['recent'])<3:
                rows[key]['recent'].append(dict(seq,ago=int(now-t)))
        while self.peak and now-self.peak[0][0]>60:self.peak.popleft()
        return dict(inflight=len(self.calls),running=sum(r['running'] for r in rows.values()),
                    queue=sum(r['queued'] for r in rows.values()),peak=max([self.last_count]+[v for t,v in self.peak]),
                    keys=list(rows.values()))
