"""Reproduce the existing b11201 build, patch a private tree, single compiler."""
from pathlib import Path
import json, shutil, subprocess, time, os, re
from common import emit, sha, read, write
from pack_live import pack
from gentle import guard
HERE=Path(__file__).resolve().parent

def run(root,out,cfg):
    dest=root/'tmp/live-k4'
    base=dest/'base'
    src=dest/'engine'
    build=dest/'build'
    emit('pack',0,1,'bundles')
    guard(out)
    info=pack(root,out,cfg)
    emit('pack',1,1,'bundles',rows=sum(info['sizes'][1:]))
    archive=root/'tmp/lfm25-local-runtime/llama-source-b11201.tar.gz'
    props=read(root/'experiments/adaptive-dspark/dynaspec/engine/build.json')
    assert sha(archive)==props['source_tar_sha256']==cfg['archive_sha256']
    def cmd(*args,**kwargs):
        print('command',list(map(str,args)),flush=True)
        subprocess.run(args,check=True,**kwargs)
    patches=cfg['patches']
    for name,value in patches.items():
        assert sha(root/name)==value==props['patch_sha256'][name]
    if not (base/'.ready').exists():
        base.mkdir(exist_ok=True)
        cmd('tar','-xzf',archive,'--strip-components=1','-C',base)
        for name in patches:
            with (root/name).open('rb') as f:
                cmd('patch','-s','-d',base,'-p1',stdin=f)
        write(base/'.ready',patches)
    assert read(base/'.ready')==patches
    if not src.exists():
        shutil.copytree(base,src,symlinks=True)
    with (HERE/'live.patch').open('rb') as f:
        # Apply only on clean sources. A retry preserves the CMake cache.
        prefix=out/'changed'
        paths=['src/CMakeLists.txt','src/models/dflash.cpp','common/speculative.cpp']
        for name in paths:
            (prefix/name).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(base/name,prefix/name)
        cmd('patch','-s','-d',prefix,'-p1',stdin=f)
        for name in paths+['src/live-k4.cpp','src/live-k4.h']:
            source=HERE/Path(name).name if name.startswith('src/live-') else prefix/name
            if not (src/name).exists() or sha(source)!=sha(src/name):
                shutil.copyfile(source,src/name)
    guard(out)
    emit('build',0,100,'percent')
    cmd('cmake','-S',src,'-B',build,'-DCMAKE_BUILD_TYPE=Release',
        '-DGGML_METAL=ON','-DGGML_ACCELERATE=ON','-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_APP=OFF',
        '-DLLAMA_BUILD_SERVER=ON','-DLLAMA_BUILD_UI=OFF','-DLLAMA_USE_PREBUILT_UI=OFF',
        '-DLLAMA_BUILD_NUMBER=11201','-DLLAMA_BUILD_COMMIT='+props['source_commit'])
    prev=0
    build_cmd=['cmake','--build',str(build),'--target','llama-server','-j1']
    print('command',build_cmd,flush=True)
    with subprocess.Popen(build_cmd,stdout=subprocess.PIPE,text=True) as proc:
        for line in proc.stdout:
            print(line.rstrip(),flush=True)
            m=re.search(r'\[\s*(\d+)%\]',line)
            if m and int(m[1])>=prev+3:
                prev=min(99,int(m[1]))
                emit('build',prev,100,'percent')
        assert proc.wait()==0, 'build failed'
    libs={name:sha(build/'bin'/name) for name in cfg['engine']}
    result=dict(engine=libs,source_commit=props['source_commit'],bundle=info,
                changes={name:sha(HERE/name) for name in ('live.patch','live-k4.h','live-k4.cpp')})
    write(out/'build.json',result)
    emit('build',100,100,'percent')
    print('FINAL build',json.dumps(result))
