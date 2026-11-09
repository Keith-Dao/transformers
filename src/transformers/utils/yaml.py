"""This module contains YAML utils."""

import ruamel.yaml


def make_safe_handler() -> ruamel.yaml.YAML:
    """Makes a safe YAML handler.

    Returns:
        The safe YAML handler.
    """
    return ruamel.yaml.YAML(typ="safe")
