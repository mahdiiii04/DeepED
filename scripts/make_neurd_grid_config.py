from omegaconf import OmegaConf
src = "configs/gridworld/team_goal_shift_shaped/deeped.yaml"
cfg = OmegaConf.load(src)
cfg.algo_name = "neurd"
cfg.loss = OmegaConf.create({"gamma": cfg.loss.gamma, "neurd_threshold": 2.0})
if "tau" in cfg.train: del cfg.train["tau"]
cfg.train.policy_every = 4
OmegaConf.save(cfg, "configs/gridworld/team_goal_shift_shaped/neurd.yaml")
print(OmegaConf.to_yaml(cfg))
