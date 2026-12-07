from pathlib import Path
import json,hashlib,datetime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent
M1=BASE/'JCIM_STAGE_MR_20261119';M2=BASE/'JCIM_STAGE_M2R_20261119'
for name in ['scripts','protocol','reports','inputs','tables']:(ROOT/name).mkdir(parents=True,exist_ok=True)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):(ROOT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
def md(n,t):(ROOT/n).write_text(t.strip()+'\n',encoding='utf8')
