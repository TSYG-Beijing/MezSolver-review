# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load a YAML recipe as defaults while retaining CLI overrides."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException


def _flatten(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten YAML sections to argparse destination names."""
    flattened: dict[str, Any] = {}
    for key, value in mapping.items():
        name = str(key)
        if isinstance(value, Mapping):
            nested = _flatten(value)
            overlap = flattened.keys() & nested.keys()
            if overlap:
                raise ValueError(f"Duplicate YAML option(s): {sorted(overlap)}")
            flattened.update(nested)
        else:
            if name in flattened:
                raise ValueError(f"Duplicate YAML option: {name}")
            flattened[name] = value
    return flattened


def _option_for_boolean(action: argparse.Action, value: bool) -> str | None:
    """Return the flag that represents a configured boolean value."""
    if isinstance(action, argparse.BooleanOptionalAction):
        positive = next(
            option for option in action.option_strings if not option.startswith("--no-")
        )
        if value:
            return positive
        negative = next(
            (option for option in action.option_strings if option.startswith("--no-")),
            None,
        )
        return negative
    if isinstance(action, argparse._StoreTrueAction):
        return action.option_strings[0] if value else None
    if isinstance(action, argparse._StoreFalseAction):
        return None if value else action.option_strings[0]
    return None


def _yaml_arguments(
    parser: argparse.ArgumentParser, values: Mapping[str, Any]
) -> list[str]:
    """Translate YAML values to ordinary argparse tokens for normal validation."""
    actions = {action.dest: action for action in parser._actions}
    unknown = sorted(set(values) - set(actions))
    if unknown:
        raise ValueError(f"Unknown YAML training option(s): {', '.join(unknown)}")

    tokens: list[str] = []
    for name, value in values.items():
        if value is None:
            continue
        action = actions[name]
        if isinstance(value, bool):
            option = _option_for_boolean(action, value)
            if option is None:
                if not isinstance(
                    action,
                    (
                        argparse.BooleanOptionalAction,
                        argparse._StoreTrueAction,
                        argparse._StoreFalseAction,
                    ),
                ):
                    raise TypeError(f"YAML option '{name}' is not a boolean flag")
                continue
            tokens.append(option)
            continue

        option = action.option_strings[0] if action.option_strings else None
        if option is None:
            raise ValueError(f"YAML cannot set positional argument '{name}'")
        tokens.append(option)
        items = (
            value
            if isinstance(value, Sequence) and not isinstance(value, str)
            else [value]
        )
        tokens.extend(str(item) for item in items)
    return tokens


def parse_args(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    *,
    default_config=None,
    section=None,
):
    """Parse CLI args, using an optional YAML file as overridable defaults.

    CLI arguments follow the YAML-derived arguments and therefore take
    precedence. Existing invocations without ``--config`` behave unchanged.
    """
    if not any(action.dest == "config" for action in parser._actions):
        parser.add_argument(
            "--config",
            type=Path,
            help="YAML defaults; explicit CLI options take precedence",
        )
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--config", type=Path, default=default_config)
    selected, remaining = selector.parse_known_args(argv)
    if selected.config is None:
        parsed = parser.parse_args(argv)
        parsed.config = None
        return parsed

    try:
        values = load_yaml(selected.config, section)
        defaults = _flatten(values)
        # For example, an explicit --resume supersedes the YAML parent checkpoint.
        explicit = {token.partition("=")[0] for token in remaining}
        for group in parser._mutually_exclusive_groups:
            if any(
                explicit.intersection(a.option_strings) for a in group._group_actions
            ):
                for action in group._group_actions:
                    defaults.pop(action.dest, None)
        config_tokens = _yaml_arguments(parser, defaults)
    except (OSError, OmegaConfBaseException, TypeError, ValueError) as exc:
        parser.error(f"cannot read config {selected.config}: {exc}")
    parsed = parser.parse_args([*config_tokens, *remaining])
    parsed.config = str(selected.config.resolve())
    return parsed


def load_yaml(path, section=None):
    """Load the full mapping or a nested section selected by a dotted path."""
    value = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if section is not None:
        for key in section.split("."):
            if not isinstance(value, Mapping) or key not in value:
                raise ValueError(f"Missing YAML section {section!r} in {path}")
            value = value[key]
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected a YAML mapping at {section or 'root'} in {path}")
    return dict(value)
