import asyncio,collections,contextlib,datetime,hashlib,hmac,json,os,pathlib,re,secrets,sqlite3,subprocess,time
import aiohttp,psutil
from aiohttp import web
from live import Live
live=Live()
P=pathlib.Path
HERE=P(__file__).resolve().parent
STATE=P(os.environ.get('QMON_STATE',P.home()/'.local/state/qwen-monitor'))
ACCESS=(STATE/'access.sha256').read_text().split()
LABELS=json.loads((STATE/'labels.json').read_text())
UP=int(os.environ.get('UPSTREAM_PORT','18080'))
PORT=int(os.environ.get('PROXY_PORT','8080'))
BASE=f'http://127.0.0.1:{UP}'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def valid(k):return any(hmac.compare_digest(digest(k),a) for a in ACCESS)
def local_key():
    e=json.loads((P.home()/'.claude/settings.json').read_text())['env']
    return e['ANTHROPIC_AUTH_TOKEN']
db=sqlite3.connect(STATE/'usage.sqlite')
db.executescript('''
CREATE TABLE IF NOT EXISTS meta(since INTEGER);
INSERT INTO meta SELECT unixepoch() WHERE NOT EXISTS(SELECT 1 FROM meta);
CREATE TABLE IF NOT EXISTS daily(d TEXT,k TEXT,i INTEGER,o INTEGER,missing INTEGER,PRIMARY KEY(d,k));
''')
since=db.execute('SELECT since FROM meta').fetchone()[0]

def account(key,i,o,missing):
    with db:
        db.execute('INSERT INTO daily VALUES(?,?,?,?,?) ON CONFLICT(d,k) DO UPDATE SET i=i+excluded.i,o=o+excluded.o,missing=missing+excluded.missing',
              (datetime.date.today().isoformat(),key,i,o,int(missing)))
def display_name(k):
    name=LABELS.get(k,'未命名').split(' ·')[0]
    return 'Mohen' if name=='Mochen' else name

def rows():
    today=datetime.date.today().isoformat()
    result={k:[0,0,0,0,0] for k in LABELS}
    for day,k,i,o,miss in db.execute('SELECT * FROM daily WHERE d>=? AND d<=?',(today[:8]+'01',today)):
        a=result.setdefault(k,[0]*5)
        if day==today:a[0]+=i;a[1]+=o
        a[2]+=i;a[3]+=o;a[4]+=miss
    return [dict(name=display_name(k),day=a[0]+a[1],month=a[2]+a[3],parts=a,active=sum(req[0]==k for req in live.calls.values())) for k,a in result.items()]
class Usage:
    def __init__(self):
        self.i=self.o=None
        self.native={}
        self.done=False
    def parse(self,line):
        if line.startswith(b'data:'):line=line[5:].strip()
        if line==b'[DONE]':self.done=True;return
        if not line.startswith((b'{',b'[')):return
        try:
            d=json.loads(line)
            if isinstance(d,list) or 'meta_info' in d:
                for j,item in enumerate(d if isinstance(d,list) else [d]):
                    m=item.get('meta_info',{})
                    if isinstance(m.get('prompt_tokens'),int) and isinstance(m.get('completion_tokens'),int):
                        self.native[item.get('index',j)]=(m['prompt_tokens'],m['completion_tokens'])
                if self.native:
                    self.i,self.o=map(sum,zip(*self.native.values()))
                return
            if d.get('type') in ('message_stop','response.completed'):self.done=True
            u=d.get('usage') or (d.get('message') or {}).get('usage') or (d.get('response') or {}).get('usage') or {}
            i=u.get('prompt_tokens',u.get('input_tokens'))
            o=u.get('completion_tokens',u.get('output_tokens'))
            if isinstance(i,int):self.i=i+sum(u.get(n) or 0 for n in ('cache_read_input_tokens','cache_creation_input_tokens'))
            if isinstance(o,int):self.o=o
        except (ValueError,TypeError,AttributeError,KeyError):pass
async def proxy(r):
    path=r.path.rstrip('/')
    gen=path in ('/generate','/v1/messages','/v1/chat/completions','/v1/completions','/v1/responses')
    if not (gen or path in ('/v1/models','/v1/messages/count_tokens','/v1/loads','/health','/health_generate','/get_model_info','/model_info','/tokenize','/detokenize')):raise web.HTTPNotFound()
    auth=r.headers.get('Authorization','')
    k=auth[7:] if auth[:7].lower()=='bearer ' else r.headers.get('x-api-key','')
    key=digest(k)
    if key not in LABELS and path != '/health':raise web.HTTPUnauthorized()
    headers={n:r.headers[n] for n in ('anthropic-version','anthropic-beta','Accept','Content-Type','X-Request-ID','x-sglang-routing-key') if n in r.headers}
    if k:headers['Authorization']='Bearer '+local_key()
    raw=await r.read()
    if gen and path in ('/v1/chat/completions','/v1/completions'):
        try:
            data=json.loads(raw)
            if data.get('stream'):
                data['stream_options']={**(data.get('stream_options') or {}),'include_usage':True}
                raw=json.dumps(data,ensure_ascii=False).encode()
        except (ValueError,AttributeError,TypeError):raise web.HTTPBadRequest()
    usage=Usage()
    count=False
    if gen:
        trace=live.begin(key)
        headers['X-Qmon-Trace']=trace
    try:
        async with client.request(r.method,BASE+path,params=r.query,data=raw,headers=headers,allow_redirects=False) as res:
            count=gen and res.status==200
            ct=res.headers.get('Content-Type','application/json')
            if 'event-stream' not in ct:
                body=await res.read()
                if count:usage.parse(body);usage.done=True
                return web.Response(body=body,status=res.status,headers={'Content-Type':ct})
            out=web.StreamResponse(status=res.status,headers={'Content-Type':ct,'Cache-Control':'no-store','X-Accel-Buffering':'no'})
            await out.prepare(r)
            buf=b''
            async for chunk in res.content.iter_any():
                lines=(buf+chunk).split(b'\n')
                buf=lines.pop()
                for line in lines:usage.parse(line.strip())
                await out.write(chunk)
            if buf:usage.parse(buf.strip())
            return out
    except (aiohttp.ClientError,asyncio.TimeoutError):
        raise web.HTTPBadGateway(text='SGLang unavailable')
    finally:
        if gen:live.finish(trace)
        if count:account(key,usage.i or 0,usage.o or 0,not usage.done or usage.i is None or usage.o is None)
def nvidia(fields,kind='gpu'):
    out=subprocess.check_output(['nvidia-smi','--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],timeout=3,text=True)
    return [line.split(', ') for line in out.splitlines()]
def gpu_info():
    cards=nvidia('uuid,index,name,utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw')
    apps=nvidia('gpu_uuid,pid,used_memory','compute-apps')
    pid=next((x.pid for x in psutil.net_connections('tcp4') if x.laddr.port==UP and x.status=='LISTEN'),None)
    procs=[]
    if pid:
        root=psutil.Process(pid)
        procs=[root]+root.children(recursive=True)
    ids={str(p.pid) for p in procs}
    ram=0
    for p in procs:
        with contextlib.suppress(OSError):
            ram+=int(re.search(r'^Pss:\s+(\d+)',P(f'/proc/{p.pid}/smaps_rollup').read_text(),re.M)[1])
    g=[]
    for uuid,idx,name,util,temp,used,total,power in cards:
        model=sum(float(m) for gpu,p,m in apps if gpu==uuid and p in ids)
        g.append(dict(id=idx,name=name,util=int(util),temp=int(temp),used=float(used)/1024,total=float(total)/1024,model=model/1024,power=float(power)))
    return dict(gpus=g,ram=ram/2**20 if ram else None,ramTotal=psutil.virtual_memory().total/2**30)
stats={'online':False,'model':'Qwen4-35b-a3b','since':since,'port':PORT,'gpus':[]}
history=collections.deque(maxlen=900)
def cpu_limit():
    try:
        limit=int(P('/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw').read_text())/1e6
        if 10<=limit<=1000:return limit
    except (OSError,ValueError):pass
    return 145
async def sample_gpu():
    stats['cpuLimit']=cpu_limit()
    psutil.cpu_percent(interval=None)
    while True:
        try:
            reading=await asyncio.to_thread(gpu_info)
            stats.update(**reading,cpuUtil=psutil.cpu_percent(interval=None))
        except Exception as e:stats.update(gpus=[],ram=None);print('gpu:',type(e).__name__,flush=True)
        await asyncio.sleep(2)
async def sample():
    prev=None
    while True:
        start=time.monotonic()
        try:
            async with client.get(BASE+'/v1/loads?include=all',headers={'Authorization':'Bearer '+local_key()},timeout=3,allow_redirects=False) as r:
                load=(await r.json())['loads'][0]
            m=load['decode_moments'] or [0]*6
            now=(m[5],m[2],load['total_prefill_uncached_tokens'],load['total_prefill_busy_us'])
            def rate(i):
                if prev is None:return None
                dt=now[i+1]-prev[i+1]
                return round((now[i]-prev[i])*1e6/dt,2) if dt>0 else 0
            stats.update(online=True,decode=rate(0),prefill=rate(2),running=load['num_running_reqs'],queue=load['num_waiting_reqs'],limit=load['max_running_requests'])
            prev=now
        except Exception as e:
            stats.update(online=False,decode=None,prefill=None,running=None,queue=None)
            prev=None
        t=int(time.time())
        history.append(dict(t=t,decode=stats['decode'],prefill=stats['prefill'],cpu=stats.get('cpuUtil'),gpuW=round(sum(g['power'] for g in stats['gpus']),2) if stats['gpus'] else None))
        await asyncio.sleep(max(.1,2-(time.monotonic()-start)))
sessions={}
def authorized(r):
    auth=r.headers.get('Authorization','')
    return (auth.startswith('Bearer ') and valid(auth[7:])) or sessions.get(r.headers.get('X-Session',''),0)>time.time()
@web.middleware
async def secure(r,handler):
    if r.host.split(':')[0] not in ('localhost','127.0.0.1'):raise web.HTTPForbidden()
    try:out=await handler(r)
    except web.HTTPException as e:out=web.Response(status=e.status)
    out.headers.update({'Cache-Control':'no-store','Content-Security-Policy':"default-src 'none'; script-src 'self'; img-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer'})
    return out
async def page(r):
    name={'/':'index.html','/ui.js':'ui.js','/ui.css':'ui.css','/qwen-monitor.svg':'qwen-monitor.svg'}[r.path]
    return web.Response(body=(HERE/name).read_bytes(),content_type={'html':'text/html','js':'text/javascript','css':'text/css','svg':'image/svg+xml'}[name.split('.')[-1]],charset='utf-8')
async def api(r):
    if r.path=='/login':
        if not valid(r.headers.get('Authorization','').removeprefix('Bearer ')):
            await asyncio.sleep(.4)
            raise web.HTTPUnauthorized()
        now=time.time()
        for k in list(sessions):
            if sessions[k]<now:del sessions[k]
        token=secrets.token_urlsafe(32)
        sessions[token]=now+43200
        return web.json_response({'session':token})
    if not authorized(r):raise web.HTTPUnauthorized()
    if r.path=='/logout':
        sessions.pop(r.headers.get('X-Session',''),None)
        return web.Response(status=204)
    state=live.snapshot(LABELS,display_name)
    if r.path=='/api/live':
        return web.json_response(dict(state,limit=stats.get('limit'),online=stats['online']))
    return web.json_response(dict(stats,keys=rows(),history=list(history),ts=int(time.time()),live=state))
async def main():
    global client
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None,sock_connect=5,sock_read=1800),cookie_jar=aiohttp.DummyCookieJar(),trust_env=False) as client:
        monitor=web.Application(middlewares=[secure])
        for path in ('/','/ui.js','/ui.css','/qwen-monitor.svg'):monitor.router.add_get(path,page)
        monitor.router.add_get('/api/stats',api)
        monitor.router.add_get('/api/live',api)
        await live.bind(STATE/'events.sock')
        for path in ('/login','/logout'):monitor.router.add_post(path,api)
        gateway=web.Application(client_max_size=128*1024**2)
        gateway.router.add_route('*','/{tail:.*}',proxy)
        for app,port in [(monitor,8787),(gateway,PORT)]:
            runner=web.AppRunner(app,access_log=None,handler_cancellation=True)
            await runner.setup()
            await web.TCPSite(runner,'127.0.0.1',port).start()
            if app is gateway and port!=8081:
                await web.TCPSite(runner,'127.0.0.1',8081).start()
        await asyncio.gather(sample(),sample_gpu())
if __name__=='__main__':asyncio.run(main())
