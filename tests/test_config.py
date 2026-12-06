from so_survey import config


def test_paths_are_inside_repo():
    for path in (config.RAW_DIR, config.PROCESSED_DIR, config.FIGURES_DIR, config.TABLES_DIR):
        assert config.ROOT in path.parents
