import s3fs, sys, pathlib
s3=s3fs.S3FileSystem(anon=True,client_kwargs={'endpoint_url':'https://s3.bgc-jena.mpg.de:9000'})
for sp in sys.argv[1:]:
    fs=s3.find(f'earthnet/earthnet2021x/{sp}')
    for i,f in enumerate(fs):
        out=pathlib.Path(f.replace('earthnet/earthnet2021x/',''))
        if out.exists(): continue
        out.parent.mkdir(parents=True,exist_ok=True); s3.get(f,str(out))
        if i%200==0: print(sp,i,len(fs),flush=True)
    print('done',sp,flush=True)
