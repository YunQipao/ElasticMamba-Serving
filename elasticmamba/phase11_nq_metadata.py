"""Bounded public NQ metadata-column collection for the post-hoc source audit.

Requires requests and pyarrow. Output examples remain private; publish the receipt only.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import time

import requests
import pyarrow.parquet as pq

class Ranges(io.RawIOBase):
 def __init__(self,row,revision):
  super().__init__();self.pos=0;self.size=row['size'];self.url=row['url'].replace('refs%2Fconvert%2Fparquet',revision);self.s=requests.Session();self.transferred=0;self.calls=0
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  if self.pos<0:raise ValueError('negative seek')
  return self.pos
 def read(self,n=-1):
  n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
  if n<=0:return b''
  if n>8*2**20:raise RuntimeError('metadata read requested too much')
  start=self.pos;end=start+n-1
  r=self.s.get(self.url+f'?download=true&ems11_range={start}-{end}',headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=25)
  if r.status_code!=206:r.close();raise RuntimeError('Range unavailable '+str(r.status_code))
  cr=r.headers.get('Content-Range','');expected=f'bytes {start}-{end}/{self.size}'
  if cr!=expected:r.close();raise RuntimeError('unexpected content range '+cr)
  data=r.content;r.close()
  if len(data)!=n:raise RuntimeError('incomplete range')
  self.pos+=n;self.transferred+=len(data);self.calls+=1;return data


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--index',type=Path,required=True)
 parser.add_argument('--private-output',type=Path,required=True)
 parser.add_argument('--receipt',type=Path,required=True)
 args=parser.parse_args()
 index=json.loads(args.index.read_text());revision=index['revision']
 def collect(row):
  f=Ranges(row,revision)
  try:
   table=pq.ParquetFile(f,pre_buffer=False).read(columns=['id','question.text','document.url','document.title'],use_threads=False)
   rows=[{'id':x['id'],'question':x['question']['text'],'url':x['document']['url'],'title':x['document']['title']} for x in table.to_pylist()]
   blob=json.dumps(rows,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
   return rows,{'file':row['filename'],'url':f.url,'rows':len(rows),'range_bytes':f.transferred,'range_requests':f.calls,'selected_column_json_sha256':hashlib.sha256(blob).hexdigest()}
  finally:f.s.close();f.close()
 start=time.perf_counter()
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:parts=list(pool.map(collect,index['files']))
 rows=[r for a,_ in parts for r in a]
 args.private_output.write_text(json.dumps(rows,ensure_ascii=False))
 receipt={'dataset':index['dataset'],'revision':revision,'split':'validation','only_columns':['id','question.text','document.url','document.title'],'records':len(rows),'files':[b for _,b in parts],'wall_s':time.perf_counter()-start,'scope':'Metadata only via bounded HTTP ranges; selected-column hashes are not full-parquet hashes.'}
 args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
