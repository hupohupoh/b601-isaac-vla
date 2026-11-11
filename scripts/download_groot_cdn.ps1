param([ValidateSet('1','2')][string]$Shard='1')
# Public model only. Temporary official CDN URL stays in memory and SSH stdin.
# This operational helper does not import torch or read any existing credentials.
$taskDownload = @'
import os,json,shlex,subprocess,pathlib,sys
from huggingface_hub import get_hf_file_metadata,hf_hub_url
number=sys.argv[1]
files={
 '1':('model-00001-of-00002.safetensors',4990519232,'8a1a1d8a33c99103c7c80c136073c5bb8bfe9ca8f7a970c93c033ea89742906d'),
 '2':('model-00002-of-00002.safetensors',1919980184,'c3f61940deb2007ba1ad7743013b57f0f8462356151db9655175d7aca2d40661')}
name,size,digest=files[number]
metadata=get_hf_file_metadata(hf_hub_url('nvidia/GR00T-N1.7-3B',name,revision='373d34e2723d928870157d07dc216a19a624b5bb'),token=False)
remote="""import json,sys,time,urllib.request,urllib.parse,socket,pathlib,hashlib,os
p=json.load(sys.stdin);root=pathlib.Path('/data/user/wangminghang/sirui_pj/b601_isaac_vla')
assert p['name'] in ['model-00001-of-00002.safetensors','model-00002-of-00002.safetensors']
target=root/'models/GR00T-N1.7-3B'/p['name'];expected=p['size']
def validate_official(url):
 parsed=urllib.parse.urlparse(url);host=(parsed.hostname or '').lower()
 if parsed.scheme!='https' or not (host=='huggingface.co' or host.endswith('.hf.co') or host.endswith('.huggingface.co')):raise ValueError('Non-official HTTPS CDN rejected')
validate_official(p['url'])
class OfficialRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  validate_official(newurl)
  return super().redirect_request(req,fp,code,msg,headers,newurl)
opener=urllib.request.build_opener(OfficialRedirect())
original=socket.getaddrinfo
socket.getaddrinfo=lambda host,port,family=0,type=0,proto=0,flags=0:original(host,port,socket.AF_INET,type,proto,flags)
report={'filename':p['name'],'pid':os.getpid(),'source':'official HF metadata token=False to official CDN, URL kept in memory','expected_bytes':expected,'expected_sha256':p['sha256']}
log=(root/'logs'/('cdn_'+p['name']+'.log')).open('a')
def emit(d):
 line=json.dumps(d);print(line,flush=True);log.write(line+'\\n');log.flush()
emit({'pid':os.getpid(),'filename':p['name'],'resume_from':target.stat().st_size if target.exists() else 0})
started=time.monotonic()
try:
 for attempt in range(3):
  offset=target.stat().st_size if target.exists() else 0
  if offset==expected:break
  if offset>expected:raise ValueError('Existing file exceeds expected bytes')
  try:
   headers={'Range':'bytes='+str(offset)+'-'} if offset else {}
   with opener.open(urllib.request.Request(p['url'],headers=headers),timeout=20) as response:
    cr=response.headers.get('Content-Range')
    if offset and (response.status!=206 or cr!='bytes '+str(offset)+'-'+str(expected-1)+'/'+str(expected)):raise ValueError('Server did not confirm exact resume range')
    if not offset and response.status not in [200,206]:raise ValueError('Unexpected download status')
    emit({'status':response.status,'host':urllib.parse.urlparse(response.url).hostname,'range':cr})
    total=offset;last=offset
    with target.open('ab') as output:
     while True:
      data=response.read(1024*1024)
      if not data:break
      if total+len(data)>expected:raise ValueError('Response exceeds expected model size')
      output.write(data);total+=len(data)
      if total-last>=268435456:emit({'bytes':total,'expected':expected,'elapsed_s':round(time.monotonic()-started,2)});last=total
   if target.stat().st_size!=expected:raise ValueError('Incomplete response')
   break
  except Exception as exc:
   emit({'attempt':attempt+1,'error_type':type(exc).__name__,'retained_bytes':target.stat().st_size if target.exists() else 0})
   if attempt==2:raise
 if target.stat().st_size!=expected:raise ValueError('Model size mismatch')
 h=hashlib.sha256()
 with target.open('rb') as source:
  for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block)
 report.update(actual_bytes=target.stat().st_size,actual_sha256=h.hexdigest(),matches=h.hexdigest()==p['sha256'],elapsed_s=round(time.monotonic()-started,3))
 if not report['matches']:raise ValueError('Official model SHA256 mismatch')
 report['state']='complete_verified'
except Exception as exc:
 report.update(state='failed',error_type=type(exc).__name__,retained_bytes=target.stat().st_size if target.exists() else 0)
finally:
 (root/'reports'/('groot_cdn_'+p['name']+'.json')).write_text(json.dumps(report,indent=2));emit(report);log.close()
sys.exit(0 if report['state']=='complete_verified' else 2)"""
cmd=['ssh','-i',str(pathlib.Path(os.environ['USERPROFILE'])/'.ssh/24_wangminghang'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-p','22','wangminghang@10.100.100.24','python3 -u -c '+shlex.quote(remote)]
payload={'url':metadata.location,'name':name,'size':size,'sha256':digest}
print('Public CDN transfer local supervisor PID',os.getpid(),'shard',number,flush=True)
r=subprocess.run(cmd,input=json.dumps(payload),text=True,timeout=1500)
sys.exit(r.returncode)
'@
$taskDownload | & 'C:\Users\kiki\Documents\ChatGPT\rebot\sirui_pj\b601_isaac_vla\environments\hf-auth\Scripts\python.exe' - $Shard

