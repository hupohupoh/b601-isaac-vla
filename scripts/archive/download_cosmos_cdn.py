"""Authorized one-off transfer: SDK auth locally, temporary CDN URL via SSH stdin.

No permanent credential is sent to the server. URLs, headers, and exception
messages are deliberately excluded from output and reports.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys

from huggingface_hub import get_hf_file_metadata, hf_hub_url

logging.getLogger("huggingface_hub").setLevel(logging.CRITICAL)
ROOT = Path(__file__).resolve().parents[1]
REPO = "nvidia/Cosmos-Reason2-2B"
REVISION = "9ce19a195e423419c349abfc86fd07178b230561"
SIZE = 4877470304
DIGEST = "fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede"
REMOTE_ROOT = "/data/user/wangminghang/sirui_pj/b601_isaac_vla"
HOST = "wangminghang@10.100.100.24"
KEY = str(Path(os.environ["USERPROFILE"]) / ".ssh" / "24_wangminghang")
SSH_OPTIONS = ["-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]

REMOTE_CODE = r'''
import hashlib,json,os,pathlib,socket,sys,time,urllib.parse,urllib.request
p=json.load(sys.stdin)
root=pathlib.Path('/data/user/wangminghang/sirui_pj/b601_isaac_vla')
folder=root/'models'/'Cosmos-Reason2-2B'
folder.mkdir(parents=True,exist_ok=True)
assert folder.resolve().is_relative_to(root.resolve())
target=folder/'model.safetensors'
partial=folder/'model.safetensors.incomplete'
expected=4877470304
digest='fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede'
assert p['size']==expected and p['sha256']==digest
def validate_official(url):
 parsed=urllib.parse.urlparse(url)
 host=(parsed.hostname or '').lower()
 if parsed.scheme!='https' or parsed.username or parsed.password or parsed.port not in (None,443):
  raise ValueError('Non-HTTPS CDN rejected')
 if not (host=='huggingface.co' or host.endswith('.hf.co') or host.endswith('.huggingface.co')):
  raise ValueError('Non-official CDN rejected')
validate_official(p['url'])
class OfficialRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  validate_official(newurl)
  return super().redirect_request(req,fp,code,msg,headers,newurl)
opener=urllib.request.build_opener(OfficialRedirect())
original=socket.getaddrinfo
socket.getaddrinfo=lambda host,port,family=0,type=0,proto=0,flags=0:original(host,port,socket.AF_INET,type,proto,flags)
started=time.monotonic()
report={'repo_id':'nvidia/Cosmos-Reason2-2B','revision':p['revision'],
 'pid':os.getpid(),'source':'official temporary CDN URL via SSH stdin; no HF permanent token',
 'expected_bytes':expected,'expected_sha256':digest,'connections':1,
 'gpu_used':False,'model_code_executed':False,'credential_values_recorded':False}
def emit(data):
 print(json.dumps(data),flush=True)
def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for data in iter(lambda:stream.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()
try:
 # A bounded 1 MiB range proves CDN access before a full request is issued.
 probe_bytes=1024*1024
 request=urllib.request.Request(p['url'],headers={'Range':'bytes=0-'+str(probe_bytes-1)})
 with opener.open(request,timeout=30) as response:
  validate_official(response.url)
  assert response.status==206
  assert response.headers.get('Content-Range')=='bytes 0-'+str(probe_bytes-1)+'/'+str(expected)
  assert int(response.headers.get('Content-Length','-1'))==probe_bytes
  probe=response.read(probe_bytes+1)
  assert len(probe)==probe_bytes
  report['range_probe']={'status':206,'bytes':len(probe),'host':urllib.parse.urlparse(response.url).hostname}
  emit({'range_probe':report['range_probe']})
 if target.exists():
  if target.stat().st_size!=expected or sha256(target)!=digest:
   raise ValueError('Existing final file fails official verification; refusing overwrite')
 else:
  for attempt in range(3):
   offset=partial.stat().st_size if partial.exists() else 0
   if offset==expected:break
   if offset>expected:raise ValueError('Partial exceeds expected size')
   try:
    headers={'Range':'bytes='+str(offset)+'-'} if offset else {}
    with opener.open(urllib.request.Request(p['url'],headers=headers),timeout=30) as response:
     validate_official(response.url)
     if offset or response.status==206:
      assert response.status==206
      assert response.headers.get('Content-Range')=='bytes '+str(offset)+'-'+str(expected-1)+'/'+str(expected)
     else:
      assert response.status==200
     assert int(response.headers.get('Content-Length','-1'))==expected-offset
     emit({'download_status':response.status,'host':urllib.parse.urlparse(response.url).hostname,'resume_from':offset})
     total=offset;last=offset
     with partial.open('ab') as output:
      while True:
       if time.monotonic()-started>900:raise TimeoutError('Transfer time limit exceeded')
       data=response.read(1024*1024)
       if not data:break
       if total+len(data)>expected:raise ValueError('Response exceeds expected bytes')
       output.write(data);total+=len(data)
       if total-last>=256*1024*1024:
        emit({'bytes':total,'expected_bytes':expected,'elapsed_s':round(time.monotonic()-started,2)});last=total
      output.flush();os.fsync(output.fileno())
    if partial.stat().st_size!=expected:raise ValueError('Incomplete response')
    break
   except Exception as exc:
    emit({'attempt':attempt+1,'error_type':type(exc).__name__,'retained_bytes':partial.stat().st_size if partial.exists() else 0})
    if attempt==2:raise
  if partial.stat().st_size!=expected or sha256(partial)!=digest:
   raise ValueError('Official size or SHA-256 mismatch')
  partial.replace(target)
 report.update(status='complete_verified',actual_bytes=target.stat().st_size,actual_sha256=digest,
               elapsed_s=round(time.monotonic()-started,3))
except Exception as exc:
 report.update(status='failed',error_type=type(exc).__name__,
               retained_bytes=partial.stat().st_size if partial.exists() else 0)
finally:
 (root/'reports').mkdir(exist_ok=True)
 (root/'reports'/'cosmos_cdn_download.json').write_text(json.dumps(report,indent=2))
 emit(report)
sys.exit(0 if report['status']=='complete_verified' else 2)
'''


def main():
    local_report = json.loads((ROOT / "reports" / "cosmos_download.json").read_text(encoding="utf-8"))
    assert local_report["status"] == "complete" and local_report["revision"] == REVISION
    model_dir = ROOT / "models" / "Cosmos-Reason2-2B"
    assert model_dir.resolve().drive.upper() == "D:"
    metadata = get_hf_file_metadata(hf_hub_url(REPO, "model.safetensors", revision=REVISION), token=True)
    assert metadata.commit_hash == REVISION and metadata.size == SIZE and metadata.etag == DIGEST
    payload = {"url": metadata.location, "size": SIZE, "sha256": DIGEST, "revision": REVISION}
    print("Remote Cosmos official CDN probe and single-stream transfer starting", flush=True)
    result = subprocess.run(["ssh", *SSH_OPTIONS, "-p", "22", HOST,
                             "python3 -u -c " + shlex.quote(REMOTE_CODE)],
                            input=json.dumps(payload), text=True, timeout=1050)
    if result.returncode:
        return result.returncode
    files = [item for item in local_report["files"] if item["path"] != "model.safetensors"]
    for item in files:
        name = item["path"]
        assert Path(name).name == name
        result = subprocess.run(["scp", *SSH_OPTIONS, "-P", "22", str(model_dir / name),
                                 HOST + ":" + REMOTE_ROOT + "/models/Cosmos-Reason2-2B/" + name], timeout=120)
        if result.returncode:
            return result.returncode
        print("COPIED", name, item["bytes"], flush=True)
    verification = r'''
import hashlib,json,pathlib,sys
p=json.load(sys.stdin);root=pathlib.Path('/data/user/wangminghang/sirui_pj/b601_isaac_vla')
folder=root/'models'/'Cosmos-Reason2-2B'
report={'repo_id':p['repo_id'],'revision':p['revision'],'status':'complete_verified','files':[],'credential_values_recorded':False}
for item in p['files']:
 assert pathlib.Path(item['path']).name==item['path']
 path=folder/item['path'];h=hashlib.sha256()
 with path.open('rb') as stream:
  for data in iter(lambda:stream.read(8*1024*1024),b''):h.update(data)
 assert path.stat().st_size==item['bytes'] and h.hexdigest()==item['sha256']
 report['files'].append({'path':item['path'],'bytes':path.stat().st_size,'sha256':h.hexdigest()})
report['total_bytes']=sum(item['bytes'] for item in report['files'])
(root/'reports'/'cosmos_download.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
'''
    result = subprocess.run(["ssh", *SSH_OPTIONS, "-p", "22", HOST,
                             "python3 -u -c " + shlex.quote(verification)],
                            input=json.dumps(local_report), text=True, capture_output=True, timeout=180)
    if result.returncode:
        print("Remote final verification failed; returncode", result.returncode, flush=True)
        return result.returncode
    remote_report = json.loads(result.stdout)
    (ROOT / "reports" / "cosmos_remote_download.json").write_text(json.dumps(remote_report, indent=2), encoding="utf-8")
    print("REMOTE_COMPLETE", len(remote_report["files"]), remote_report["total_bytes"], flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("FAILED", type(exc).__name__, flush=True)
        raise SystemExit(2)
