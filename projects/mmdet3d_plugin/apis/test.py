from mmengine.runner import Runner


def custom_multi_gpu_test(cfg):
    runner = Runner.from_cfg(cfg)
    return runner.test()
