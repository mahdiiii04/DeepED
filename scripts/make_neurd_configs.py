from omegaconf import OmegaConf
for g in ("rotating_potential", "biased_rps", "battle_of_sexes"):
    cfg = OmegaConf.load(f"configs/matrix_games/{g}/deeped.yaml")
    cfg.algo_name = "neurd"
    cfg.loss = OmegaConf.create({"gamma": cfg.loss.gamma, "neurd_threshold": 2.0})
    if "tau" in cfg.train: del cfg.train["tau"]
    cfg.train.policy_every = 4
    OmegaConf.save(cfg, f"configs/matrix_games/{g}/neurd.yaml")
    print(g, "ok")
