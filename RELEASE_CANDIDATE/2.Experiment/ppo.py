from __future__ import annotations

import os

import numpy as np
import torch
import torch.optim as optim

try:
    from .feedforward_networks import MLPActorCritic
    from .utils import RunningMeanStd, set_seed
except ImportError:
    from feedforward_networks import MLPActorCritic
    from utils import RunningMeanStd, set_seed

class PPOTrainer:
    def __init__(self, env, cfg):
        self.env=env; self.cfg=cfg; set_seed(cfg.seed); self.device=torch.device(cfg.device)
        self.agent=MLPActorCritic(env.observation_space.shape[0], env.action_space.shape[0], cfg.hidden_size).to(self.device)
        self.optimizer=optim.Adam(self.agent.parameters(), lr=cfg.lr, eps=1e-5)
        self.obs_rms=RunningMeanStd(shape=(env.observation_space.shape[0],))

    def train(self):
        cfg=self.cfg; obs_dim=self.env.observation_space.shape[0]; act_dim=self.env.action_space.shape[0]
        num_updates=max(1,cfg.total_timesteps//cfg.num_steps)
        obs_buf=torch.zeros((cfg.num_steps,obs_dim),device=self.device); act_buf=torch.zeros((cfg.num_steps,act_dim),device=self.device); logp_buf=torch.zeros((cfg.num_steps,),device=self.device); rew_buf=torch.zeros((cfg.num_steps,),device=self.device); val_buf=torch.zeros((cfg.num_steps,),device=self.device); done_buf=torch.zeros((cfg.num_steps,),device=self.device)
        rows=[]; obs,_=self.env.reset(seed=cfg.seed); self.obs_rms.update(np.array([obs])); obs_norm=self.obs_rms.normalize(obs); ep_reward=0.0; ep_steps=0; ep_idx=0
        for _ in range(num_updates):
            for step in range(cfg.num_steps):
                obs_tensor=torch.as_tensor(obs_norm,dtype=torch.float32,device=self.device)
                obs_buf[step]=obs_tensor
                with torch.no_grad(): action,logp,_,value=self.agent.get_action_and_value(obs_tensor.unsqueeze(0))
                act_buf[step]=action.flatten(); logp_buf[step]=logp.flatten(); val_buf[step]=value.flatten()
                act_np=torch.tanh(action).cpu().numpy().flatten()
                next_obs,reward,terminated,truncated,info=self.env.step(act_np)
                rew_buf[step]=float(reward); done_buf[step]=float(terminated or truncated); ep_reward += float(reward); ep_steps += 1
                self.obs_rms.update(np.array([next_obs])); obs_norm=self.obs_rms.normalize(next_obs)
                if terminated or truncated:
                    ep_idx += 1; rows.append({'episode':ep_idx,'reward':ep_reward,'steps':ep_steps,'is_success':int(info.get('is_success',0)),'is_collision':int(info.get('is_collision',0)),'risk':float(info.get('risk',0.0)),'min_sep':float(info.get('min_sep',np.nan))}); obs,_=self.env.reset(); obs_norm=self.obs_rms.normalize(obs); ep_reward=0.0; ep_steps=0
            with torch.no_grad():
                next_value=self.agent.get_value(torch.as_tensor(obs_norm,dtype=torch.float32,device=self.device).unsqueeze(0)).flatten(); adv=torch.zeros_like(rew_buf); last=0
                for t in reversed(range(cfg.num_steps)):
                    nextnonterminal=1.0-done_buf[t]; nextvalues=next_value if t==cfg.num_steps-1 else val_buf[t+1]; delta=rew_buf[t]+cfg.gamma*nextvalues*nextnonterminal-val_buf[t]; last=delta+cfg.gamma*cfg.gae_lambda*nextnonterminal*last; adv[t]=last
                ret=adv+val_buf
            inds=np.arange(cfg.num_steps)
            for _ in range(cfg.num_epochs):
                np.random.shuffle(inds)
                for start in range(0,cfg.num_steps,cfg.minibatch_size):
                    mb=inds[start:start+cfg.minibatch_size]
                    _,newlogp,ent,newvalue=self.agent.get_action_and_value(obs_buf[mb], act_buf[mb]); logratio=newlogp-logp_buf[mb]; ratio=torch.exp(logratio); mb_adv=adv[mb]; mb_adv=(mb_adv-mb_adv.mean())/(mb_adv.std()+1e-8); pg1=-mb_adv*ratio; pg2=-mb_adv*torch.clamp(ratio,1-cfg.clip_coef,1+cfg.clip_coef); pg_loss=torch.max(pg1,pg2).mean(); v_loss=0.5*((newvalue.flatten()-ret[mb])**2).mean(); loss=pg_loss-cfg.ent_coef*ent.mean()+cfg.vf_coef*v_loss; self.optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.agent.parameters(),cfg.max_grad_norm); self.optimizer.step()
        return rows

    def save(self,path):
        os.makedirs(os.path.dirname(path),exist_ok=True)
        torch.save({
            'agent': self.agent.state_dict(),
            'obs_rms': self.obs_rms.state_dict(),
        }, path)

    def load(self,path):
        ckpt=torch.load(path,map_location=self.device,weights_only=False)
        if isinstance(ckpt, dict) and 'agent' in ckpt:
            self.agent.load_state_dict(ckpt['agent'])
            if 'obs_rms' in ckpt:
                self.obs_rms.load_state_dict(ckpt['obs_rms'])
            return
        self.agent.load_state_dict(ckpt)
