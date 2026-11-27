# Produces: ignored original public-data ZIPs under data/raw/; no preprocessing.
# Run: python scripts/download_public_data.py --dataset adult
"""Download an official public dataset without adding records to version control."""
from pathlib import Path
import argparse,hashlib,json,urllib.request

URLS={
    'acs2018_ca':'https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip',
    'adult':'https://archive.ics.uci.edu/static/public/2/adult.zip',
    'bank':'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip',
    'dropout':'https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip',
    'heart':'https://archive.ics.uci.edu/static/public/45/heart+disease.zip',
    'oulad':'https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip'}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',choices=URLS); p.add_argument('--list',action='store_true'); p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'data/raw'); args=p.parse_args()
    if args.list: print(json.dumps(URLS,indent=2)); return
    if not args.dataset: p.error('--dataset is required unless --list is used')
    args.output_dir.mkdir(parents=True,exist_ok=True); target=args.output_dir/(args.dataset+'.zip'); digest=hashlib.sha256()
    request=urllib.request.Request(URLS[args.dataset],headers={'User-Agent':'DP-TabAudit public-data downloader'})
    if target.exists(): raise FileExistsError(f'Refusing to overwrite {target}')
    with urllib.request.urlopen(request,timeout=120) as response,target.open('xb') as f:
        for block in iter(lambda:response.read(1024*1024),b''): digest.update(block); f.write(block)
    print(json.dumps({'file':str(target),'url':URLS[args.dataset],'sha256':digest.hexdigest()},indent=2))


if __name__=='__main__': main()
