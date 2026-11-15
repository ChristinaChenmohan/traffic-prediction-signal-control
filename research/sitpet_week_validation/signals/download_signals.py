"""Resume official ZIP using bounded range requests; validate official MD5."""
import concurrent.futures
import hashlib
import pathlib
import shutil
import time
import urllib.request
import zipfile

OUT=pathlib.Path(__file__).resolve().parent
URL='https://zenodo.org/api/records/19231310/files/signals.zip/content'
SIZE=72354318
MD5='945c9ac0aabd696f43f7e896507b6f87'


def fetch(task):
    i,start,end=task
    file=OUT/f'download_part_{i:03d}.bin'
    if file.exists() and file.stat().st_size==end-start+1:
        return file
    for attempt in range(6):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=60) as r:
                assert r.status==206,(r.status,dict(r.headers))
                assert r.headers['Content-Range'].startswith(f'bytes {start}-{end}/'),dict(r.headers)
                with file.open('wb') as f:
                    shutil.copyfileobj(r,f)
            assert file.stat().st_size==end-start+1
            print(f'part {i} complete: {start}-{end}',flush=True)
            return file
        except Exception as e:
            print(f'part {i} attempt {attempt+1}: {type(e).__name__}: {e}',flush=True)
            time.sleep(min(2**attempt,10))
    raise RuntimeError(f'part {i} failed')


def main():
    final=OUT/'verified_signals.zip'
    if final.exists() and hashlib.md5(final.read_bytes()).hexdigest()==MD5:
        with zipfile.ZipFile(final) as z: z.extractall(OUT/'raw')
        return
    partial=OUT/'signals.zip'
    prefix=min(partial.stat().st_size,SIZE) if partial.exists() else 0
    # Existing downloader may still own its original file: only copy its stable prefix.
    prefixfile=OUT/'download_prefix.bin'
    prefixfile.write_bytes(b'')
    if prefix:
        with prefixfile.open('wb') as f, partial.open('rb') as g:
            remaining=prefix
            while remaining:
                b=g.read(min(1024*1024,remaining)); assert b
                f.write(b); remaining-=len(b)
    step=2*1024*1024
    tasks=[(i,a,min(a+step,SIZE)-1) for i,a in enumerate(range(prefix,SIZE,step))]
    print(f'Reusing {prefix} bytes; downloading {len(tasks)} bounded parts',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        files=list(pool.map(fetch,tasks))
    with final.open('wb') as f:
        for p in [prefixfile]+files:
            with p.open('rb') as g: shutil.copyfileobj(g,f)
    assert final.stat().st_size==SIZE
    assert hashlib.md5(final.read_bytes()).hexdigest()==MD5
    with zipfile.ZipFile(final) as z: z.extractall(OUT/'raw')
    for p in [prefixfile]+files: p.unlink()
    print('Official size, MD5, extraction passed',flush=True)


if __name__=='__main__': main()
