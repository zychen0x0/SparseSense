from mmengine.runner import Runner


def custom_train_model(cfg):
    runner = Runner.from_cfg(cfg)
    runner.train()
    return runner
