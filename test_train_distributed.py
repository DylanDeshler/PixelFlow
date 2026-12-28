"""Run directly for CPU/Gloo or add --cuda to compare one GPU with two GPUs via NCCL."""
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import tempfile

import numpy as np
import torch


def fixture(root):
    rng = np.random.default_rng(1)
    for split in ('train','val'):
        data = root if split == 'train' else root/'val'
        data.mkdir(exist_ok=True)
        (data/'meta.json').write_text(json.dumps(dict(n=19,img_size=16,num_classes=2,class_names=['a','b'])))
        rng.integers(256,size=(19,16,16,3),dtype='uint8').tofile(data/'images.u8')
        np.save(data/'labels.npy',np.arange(19)%2)
        lat = root/'cache'/split
        lat.mkdir(parents=True)
        np.save(lat/'latents.npy',rng.normal(size=(19,2,4,8,8)).astype('float32'))
    (root/'cache/meta.json').write_text(json.dumps(dict(vae='debug',scale=1.,latent_shape=[4,8,8],img_size=16)))
    np.savez(root/'fid_stats.npz',mu=np.zeros(3),sigma=np.eye(3))


def worker():
    # Exercise actual generation, EMA swaps and saving without downloading Inception.
    import fid
    class Metrics:
        def __init__(self, device):
            assert int(os.getenv('RANK',0)) == 0

        def features(self, x):
            feats = x.float().mean((-2,-1))
            return feats, feats

        def compute(self, feats, logits, ref):
            return 1., 1.
    fid.InceptionMetrics = Metrics
    torch.set_num_threads(1)
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0],run_name='__main__')


def train(root, name, script, ranks, steps, resume=False):
    pixel = script == 'train_jit.py'
    out = root/name
    args = dict(data_dir=root,out_dir=out,device='cuda' if '--cuda' in sys.argv else 'cpu',dtype='float32',compile=False,
                init_from='resume' if resume else 'scratch',depth=2,hidden_size=32,num_heads=2,
                patch_size=4,bottleneck_dim=16,in_context_len=0,in_context_start=1,
                kv_prefix_len=2,kv_prefix_class_tokens=True,seed=17,batch_size=4 if pixel else 8,
                gradient_accumulation_steps=2,max_updates=steps,log_interval=1,
                num_sampling_steps=2,fid_num_images=4,gen_batch_size=4,eval_loss_images=4,
                eval_every_epochs=1,grad_clip=1.,phema_stds='0.02,0.05',warmup_updates=0,blr=.01)
    if pixel:
        args.update(diag=False,wandb_log=False,progress_gif=False,trend_plots=False,optimizer_type='muon',
                    replay_inputs=True,data_workers=2 if ranks>1 else 0,sample_cfg=0.)
    else:
        args.update(recipe='sit',vae='debug',latent_dir=root/'cache',paired_latent=True,
                    probe_blocks='',decode='debug',loss_t_weight='learned',loss_weight_normalize=True,
                    disp_weight=.1,disp_kind='infonce_l2n',disp_pool='mean')
    cmd = [sys.executable]
    if ranks>1:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port = sock.getsockname()[1]
        cmd += ['-m','torch.distributed.run','--master-addr=127.0.0.1',f'--master-port={port}',f'--nproc-per-node={ranks}']
    cmd += [str(Path(__file__).resolve()),'worker',script]+[f'--{k}={v}' for k,v in args.items()]
    print(script, name, 'resume' if resume else 'start', flush=True)
    env = dict(os.environ)
    if sys.platform == 'darwin':
        env.setdefault('GLOO_SOCKET_IFNAME', 'lo0')
    subprocess.run(cmd, cwd=Path(__file__).resolve().parent, env=env,check=True,timeout=150)
    conf = json.loads((out/'config.json').read_text())['resolved']
    assert conf['effective_batch_size']==8 and conf['world_size']==ranks and conf['iters_per_epoch']==2
    assert len((out/'train_log.jsonl').read_text().splitlines())==steps
    assert (out/f'diagnostics/diag_{steps}.json').exists()
    return torch.load(out/'ckpt.pt', map_location='cpu', weights_only=False)


def integration():
    if '--cuda' in sys.argv and torch.cuda.device_count() < 2:
        raise SystemExit('--cuda requires two visible GPUs')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        fixture(root)
        for script in ['train_jit.py','train_latent.py']:
            ref=train(root,script+'-single',script,1,4)
            train(root,script+'-ddp',script,2,2)
            got=train(root,script+'-ddp',script,2,4,True)
            for key in ('model','model_ema1','model_ema2','ema1','ema2','loss_weighting'):
                if ref.get(key) is not None:
                    torch.testing.assert_close(got[key],ref[key],atol=2e-5,rtol=1e-4)
            torch.testing.assert_close(got['phema'],ref['phema'],atol=2e-5,rtol=1e-4)
            def losses(suffix):
                path=root/(script+suffix)/'train_log.jsonl'
                return [json.loads(line)['loss'] for line in path.read_text().splitlines()]
            np.testing.assert_allclose(losses('-single'),losses('-ddp'),rtol=1e-4,atol=2e-5)
            assert ref['iter_num']==got['iter_num']==4
            assert not any(k.startswith('module.') for k in got['model'])
            print(script,'passed',flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        worker()
    else:
        integration()
