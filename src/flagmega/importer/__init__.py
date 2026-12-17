# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model importers. Qwen3.5/3.8 support is registered explicitly."""

from flagmega.importer.checkpoint import (
    Checkpoint,
    DirectoryCheckpoint,
    GGUFCheckpoint,
    MemoryCheckpoint,
    TensorByteRange,
    TensorInfo,
    checkpoint_from_path,
)
from flagmega.importer.source import (
    ImportSourceLocation,
    SOURCE_LOCATION_SCHEMA,
    attach_import_source_locations,
    source_location_of,
)
from flagmega.importer.model import apply_numerical_profile, import_model, import_model_layer, importer_registry
from flagmega.importer.qwen3_5_mtp import Qwen35MTPImporter, import_qwen35_mtp
from flagmega.importer.dflash import DFlashImporter, import_dflash
from flagmega.importer.numerics import VLLM_INDUCTOR_LEVEL3, VLLM_AE10_INDUCTOR_LEVEL3
from flagmega.importer.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.importer.qwen3 import (
    Qwen3LayerConfig,
    Qwen3LayerImporter,
    Qwen3ModelImporter,
    import_qwen3_layer,
    import_qwen3_model,
)
from flagmega.importer.qwen3_5 import Qwen35Layer0Importer, Qwen35LayerConfig, import_qwen3_8_layer0
from flagmega.importer.qwen3_5_dense import supports_sm120_ordinary_decode
from flagmega.importer.qwen3_5_moe import Qwen35MoeConfig, Qwen35MoeImporter
from flagmega.importer.qwen4_exp import Qwen4ExpConfig, Qwen4ExpImporter
from flagmega.importer.gguf_in_place import InPlaceGGUFCheckpoint
from flagmega.importer.ggml_decoder import GgmlDecoderConfig, GgmlDecoderImporter

__all__ = [
    "Checkpoint",
    "DirectoryCheckpoint",
    "GGUFCheckpoint",
    "MemoryCheckpoint",
    "ModelImporterRegistry",
    "ModelImporterSpec",
    "ImportSourceLocation",
    "SOURCE_LOCATION_SCHEMA",
    "Qwen3LayerConfig",
    "Qwen3LayerImporter",
    "Qwen3ModelImporter",
    "Qwen35Layer0Importer",
    "Qwen35LayerConfig",
    "Qwen35MTPImporter",
    "import_qwen35_mtp",
    "DFlashImporter",
    "import_dflash",
    "Qwen35MoeConfig",
    "Qwen35MoeImporter",
    "GgmlDecoderConfig",
    "GgmlDecoderImporter",
    "InPlaceGGUFCheckpoint",
    "Qwen4ExpConfig",
    "Qwen4ExpImporter",
    "TensorInfo",
    "TensorByteRange",
    "checkpoint_from_path",
    "attach_import_source_locations",
    "apply_numerical_profile",
    "VLLM_INDUCTOR_LEVEL3",
    "VLLM_AE10_INDUCTOR_LEVEL3",
    "import_model",
    "import_model_layer",
    "importer_registry",
    "source_location_of",
    "import_qwen3_layer",
    "import_qwen3_model",
    "import_qwen3_8_layer0",
]
