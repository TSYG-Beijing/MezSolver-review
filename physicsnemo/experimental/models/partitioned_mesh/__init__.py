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

"""Partitioned-mesh displacement models.

Use :mod:`.model` for new code. Older recipes may still import the original
classes from this package. Resolve those names lazily to keep package discovery
independent of the model implementation.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import (
        DecoderContext,
        DynamicsCorrectionNetwork,
        OneStepPredictor,
        PartitionAutoencoder,
        TemporalPredictor,
    )

__all__ = [
    "DecoderContext",
    "DynamicsCorrectionNetwork",
    "OneStepPredictor",
    "PartitionAutoencoder",
    "TemporalPredictor",
]


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import model

    value = getattr(model, name)
    globals()[name] = value
    return value
