"""Minimal SmolVLA LIBERO single-episode evaluator.

Run with .venv-smol; use --flip rot180 for the LeRobot LIBERO image convention.
See docs/smolvla-minimal.md.
"""
import os, sys, time, json, numpy as np, torch
os.environ.setdefault('HF_HUB_OFFLINE','1')
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from ai_robot.libero.backend import LiberoBackend

def quat2axisangle(quat):
    x,y,z,w=quat; w=float(np.clip(w,-1,1)); den=np.sqrt(max(1.0-w*w,0.0))
    if den<1e-10: return np.zeros(3)
    return np.array([x,y,z],dtype=float)/den*(2*np.arccos(w))

def obs_state(obs):
    return np.concatenate([np.asarray(obs['robot0_eef_pos'],dtype=np.float32), quat2axisangle(obs['robot0_eef_quat']).astype(np.float32), np.asarray(obs['robot0_gripper_qpos'],dtype=np.float32)])

def to_t(img, flip):
    if flip=='ud': img=img[::-1]
    elif flip=='lr': img=img[:,::-1]
    elif flip=='rot180': img=img[::-1,::-1]
    elif flip=='none': pass
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2,0,1).float()/255.0

def make_raw(b, flip):
    return {
        'observation.images.image': to_t(b.render(256,256,'front'), flip).unsqueeze(0),
        'observation.images.image2': to_t(b.render(256,256,'wrist'), flip).unsqueeze(0),
        'observation.state': torch.from_numpy(obs_state(b.obs)).unsqueeze(0),
        'task': b.instruction,
    }

def main():
    suite=sys.argv[1]; task=int(sys.argv[2]); ep=int(sys.argv[3]); flip=sys.argv[4]; nact=int(sys.argv[5]); max_steps=int(sys.argv[6]); out=sys.argv[7]
    model_dir=os.environ.get('SMOL_MODEL','/hy-tmp/models/smolvla_libero')
    t0=time.time()
    policy=SmolVLAPolicy.from_pretrained(model_dir)
    policy.config.n_action_steps=nact
    policy.eval()
    pre,post=make_pre_post_processors(policy.config, pretrained_path=model_dir)
    print(f'loaded {round(time.time()-t0,1)}s nact={nact} flip={flip}',flush=True)
    b=LiberoBackend(suite,task,ep,width=256,height=256,on_demand_render=True)
    warmup=int(os.environ.get('SMOL_WARMUP_OPEN','0'))
    for _ in range(warmup):
        b.step(np.array([0,0,0,0,0,0,-1.0],dtype=float))
    policy.reset(); succ=False; step=0; queries=0; t1=time.time()
    while step<max_steps:
        raw=make_raw(b,flip)
        batch=pre(raw)
        tq=time.time()
        with torch.inference_mode(): act=policy.select_action(batch)
        queries+=1; dt=time.time()-tq
        a=post(act).detach().cpu().numpy().reshape(-1)
        b.step(a); step+=1
        if step%50==0 or step==1:
            eef=np.asarray(b.obs['robot0_eef_pos']); grip=np.asarray(b.obs['robot0_gripper_qpos'])
            print(f'step={step} q={queries} dt={dt:.2f}s a={np.round(a,2)} eef={eef.round(2)} grip={grip.round(3)}',flush=True)
        if b.check_success():
            succ=True; print('SUCCESS at',step,flush=True); break
    res={'suite':suite,'task':task,'episode':ep,'flip':flip,'nact':nact,'success':bool(succ),'steps':step,'queries':queries,'wall':round(time.time()-t1,1)}
    print('RESULT',json.dumps(res),flush=True)
    b.close(); open(out,'w').write(json.dumps(res,indent=2))

if __name__=='__main__': main()
