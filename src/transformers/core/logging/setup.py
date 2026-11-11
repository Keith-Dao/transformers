"""This module contains the logger setup."""

import logging.config


def setup(config: dict[str, object]) -> None:
    """Sets up the logger as per the config.

    Args:
        config:
            The logger config.
    """
    logging.config.dictConfig(config)
