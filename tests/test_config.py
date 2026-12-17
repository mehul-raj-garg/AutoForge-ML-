from autoforge_ml.config import RunConfig


def test_default_run_config_is_repeatable():
    config = RunConfig()

    assert config.random_seed == 42
    assert config.test_size == 0.20
