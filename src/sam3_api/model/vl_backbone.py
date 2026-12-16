# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/vl_combiner.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Visual/language backbone combiners for SAM 3 inference."""

from __future__ import annotations

from copy import copy
from typing import Any, Protocol, cast

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .core.act_ckpt import activation_ckpt_wrapper
from .core.data import NestedTensor
from .necks import Sam3DualViTDetNeck, Sam3TriViTDetNeck


class _TextBackbone(Protocol):
    """Minimum text encoder protocol used by :class:`SAM3VLBackbone`."""

    def __call__(
        self,
        text: list[str],
        input_boxes: list[object] | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode text prompts into mask, token memory, and input embeddings."""


type BackboneOutput = dict[str, Any]


class SAM3VLBackbone(nn.Module):
    """Pair a dual visual FPN with SAM 3's prompt text encoder without fusion."""

    def __init__(
        self,
        visual: Sam3DualViTDetNeck | Sam3TriViTDetNeck,
        text: nn.Module,
        compile_visual: bool = False,
        act_ckpt_whole_vision_backbone: bool = False,
        act_ckpt_whole_language_backbone: bool = False,
        scalp: int = 0,
    ) -> None:
        """Store visual and language backbones under upstream checkpoint names."""
        super().__init__()
        self.vision_backbone: nn.Module = (
            cast(nn.Module, torch.compile(visual)) if compile_visual else visual
        )
        self.language_backbone = text
        self.scalp = scalp
        self.act_ckpt_whole_vision_backbone = act_ckpt_whole_vision_backbone
        self.act_ckpt_whole_language_backbone = act_ckpt_whole_language_backbone

    def forward(
        self,
        samples: Tensor,
        captions: list[str],
        input_boxes: list[object] | None = None,
        additional_text: list[str] | None = None,
    ) -> BackboneOutput:
        """Encode image and captions and return the detector's expected dictionary."""
        output = self.forward_image(samples)
        vision_features = cast(Tensor, output["vision_features"])
        output.update(
            self.forward_text(captions, input_boxes, additional_text, vision_features.device)
        )
        return output

    def forward_image(self, samples: Tensor) -> BackboneOutput:
        """Encode one image batch with optional whole-backbone activation checkpointing."""
        wrapper = activation_ckpt_wrapper(self._forward_image_no_act_ckpt)
        return wrapper(
            samples=samples,
            act_ckpt_enable=self.act_ckpt_whole_vision_backbone and self.training,
        )

    def _forward_image_no_act_ckpt(self, samples: Tensor) -> BackboneOutput:
        """Run the dual FPN and shape its outputs for detector and interactive heads."""
        visual = cast(Sam3DualViTDetNeck, self.vision_backbone)
        sam3_features, sam3_positions, sam2_features, sam2_positions = visual.forward(samples)
        if self.scalp > 0:
            sam3_features = sam3_features[: -self.scalp]
            sam3_positions = sam3_positions[: -self.scalp]
            if sam2_features is not None and sam2_positions is not None:
                sam2_features = sam2_features[: -self.scalp]
                sam2_positions = sam2_positions[: -self.scalp]

        sam2_output: BackboneOutput | None = None
        if sam2_features is not None and sam2_positions is not None:
            sam2_output = {
                "vision_features": sam2_features[-1],
                "vision_pos_enc": sam2_positions,
                "backbone_fpn": sam2_features,
            }
        return {
            "vision_features": sam3_features[-1],
            "vision_pos_enc": sam3_positions,
            "backbone_fpn": sam3_features,
            "sam2_backbone_out": sam2_output,
        }

    def forward_text(
        self,
        captions: list[str],
        input_boxes: list[object] | None = None,
        additional_text: list[str] | None = None,
        device: torch.device | str | None = "cuda",
    ) -> BackboneOutput:
        """Encode text prompts with optional whole-language-backbone checkpointing."""
        wrapper = activation_ckpt_wrapper(self._forward_text_no_act_ckpt)
        return wrapper(
            captions=captions,
            input_boxes=input_boxes,
            additional_text=additional_text,
            device=device,
            act_ckpt_enable=self.act_ckpt_whole_language_backbone and self.training,
        )

    def _forward_text_no_act_ckpt(
        self,
        captions: list[str],
        input_boxes: list[object] | None = None,
        additional_text: list[str] | None = None,
        device: torch.device | str | None = "cuda",
    ) -> BackboneOutput:
        """Run one concatenated text batch then split auxiliary prompt results."""
        text_to_encode = copy(captions)
        if additional_text is not None:
            text_to_encode += additional_text
        text_model = cast(_TextBackbone, self.language_backbone)
        with sdpa_kernel(
            [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]
        ):
            text_attention_mask, text_memory, text_embeds = text_model(
                text_to_encode,
                input_boxes,
                device=device,
            )

        output: BackboneOutput = {}
        if additional_text is not None:
            output["additional_text_features"] = text_memory[:, -len(additional_text) :]
            output["additional_text_mask"] = text_attention_mask[-len(additional_text) :]
        output["language_features"] = text_memory[:, : len(captions)]
        output["language_mask"] = text_attention_mask[: len(captions)]
        output["language_embeds"] = text_embeds[:, : len(captions)]
        return output


class SAM3VLBackboneTri(SAM3VLBackbone):
    """VL combiner for three-head visual FPNs used by multiplex/video variants."""

    def __init__(
        self,
        visual: Sam3TriViTDetNeck,
        text: nn.Module,
        compile_visual: bool = False,
        scalp: int = 0,
    ) -> None:
        """Initialize a three-head visual/language combiner."""
        super().__init__(visual=visual, text=text, compile_visual=compile_visual, scalp=scalp)
        if not isinstance(self.vision_backbone, Sam3TriViTDetNeck):
            raise TypeError("SAM3VLBackboneTri requires an uncompiled Sam3TriViTDetNeck")

    def forward_image(
        self,
        samples: Tensor,
        *,
        need_sam3_out: bool = True,
        need_interactive_out: bool = True,
        need_propagation_out: bool = True,
    ) -> BackboneOutput:
        """Encode requested branches of the three-head FPN."""
        wrapper = activation_ckpt_wrapper(self._forward_image_tri_no_act_ckpt)
        return wrapper(
            samples=samples,
            need_sam3_out=need_sam3_out,
            need_interactive_out=need_interactive_out,
            need_propagation_out=need_propagation_out,
            act_ckpt_enable=self.act_ckpt_whole_vision_backbone and self.training,
        )

    def forward_prompt(self, samples: Tensor, *, video: bool = False) -> BackboneOutput:
        """Present the interactive FPN under the shared image predictor's cache key.

        In the upstream tri-neck, sam2_backbone_out denotes propagation only.
        A video prompt also needs its final grid to seed the first memory.
        """
        output = self.forward_image(samples, need_propagation_out=video)
        if video:
            propagation = output["sam2_backbone_out"]
            output["propagation_grid"] = (
                propagation["vision_features"],
                propagation["vision_pos_enc"][-1],
            )
        interactive = output.pop("interactive")
        interactive["backbone_fpn"] = [x.tensors for x in interactive["backbone_fpn"]]
        output["sam2_backbone_out"] = interactive
        return output

    def _forward_image_tri_no_act_ckpt(
        self,
        samples: Tensor,
        need_sam3_out: bool = True,
        need_interactive_out: bool = True,
        need_propagation_out: bool = True,
    ) -> BackboneOutput:
        """Run the tri-neck and present each requested branch under stable keys."""
        visual = cast(Sam3TriViTDetNeck, self.vision_backbone)
        (
            sam3_features,
            sam3_positions,
            interactive_features,
            interactive_positions,
            propagation_features,
            propagation_positions,
        ) = visual.forward(
            samples,
            need_sam3_out=need_sam3_out,
            need_interactive_out=need_interactive_out,
            need_propagation_out=need_propagation_out,
        )
        if self.scalp > 0:
            sam3_features, sam3_positions = (
                sam3_features[: -self.scalp],
                sam3_positions[: -self.scalp],
            )
            interactive_features, interactive_positions = (
                interactive_features[: -self.scalp],
                interactive_positions[: -self.scalp],
            )
            propagation_features, propagation_positions = (
                propagation_features[: -self.scalp],
                propagation_positions[: -self.scalp],
            )
        output: BackboneOutput = {}
        if need_sam3_out:
            last = sam3_features[-1]
            output.update(
                {
                    "vision_features": last.tensors,
                    "vision_mask": last.mask,
                    "vision_pos_enc": sam3_positions,
                    "backbone_fpn": sam3_features,
                }
            )
        if need_interactive_out:
            last = interactive_features[-1]
            output["interactive"] = {
                "vision_features": last.tensors,
                "vision_mask": last.mask,
                "vision_pos_enc": interactive_positions,
                "backbone_fpn": interactive_features,
            }
        if need_propagation_out:
            last = propagation_features[-1]
            output["sam2_backbone_out"] = {
                "vision_features": last.tensors,
                "vision_mask": last.mask,
                "vision_pos_enc": propagation_positions,
                "backbone_fpn": propagation_features,
            }
        return output


class VisionOnly(nn.Module):
    """Visual-only backbone wrapper retained for checkpoint-compatible optional paths."""

    def __init__(
        self,
        visual: nn.Module,
        n_features: int,
        forward_in_chunk_for_eval: bool = False,
        eval_chunk_size: int = 4,
        eval_cast_to_cpu: bool = False,
        scalp: int = 0,
        compile_mode: str | None = None,
        compile_extra_args: dict[str, Any] | None = None,
    ) -> None:
        """Store a visual module and optional deferred compilation configuration."""
        super().__init__()
        self.vision_backbone = visual
        self.should_compile = compile_mode is not None or compile_extra_args is not None
        self.compile_mode = compile_mode
        self.compile_extra_args = {} if compile_extra_args is None else compile_extra_args
        self.compiled = False
        self.n_features = n_features
        self.forward_in_chunk_for_eval = forward_in_chunk_for_eval
        self.eval_chunk_size = eval_chunk_size
        self.eval_cast_to_cpu = eval_cast_to_cpu
        self.scalp = scalp

    def _compile(self) -> None:
        """Compile the visual backbone once when this optional mode is requested."""
        if self.should_compile and not self.compiled:
            self.vision_backbone = cast(
                nn.Module,
                torch.compile(
                    self.vision_backbone,
                    mode=self.compile_mode,
                    **self.compile_extra_args,
                ),
            )
            self.compiled = True

    def forward_image(self, samples: Tensor) -> BackboneOutput:
        """Return visual FPN features with zero-length language placeholders elsewhere."""
        self._compile()
        visual = cast(Any, self.vision_backbone)
        features, positions = visual(samples)
        if self.scalp > 0:
            features, positions = features[: -self.scalp], positions[: -self.scalp]
        elif self.scalp < 0:
            features.pop(self.scalp)
            positions.pop(self.scalp)
        last = features[-1]
        if isinstance(last, NestedTensor):
            source, mask = last.tensors, last.mask
        else:
            source, mask = last, None
        return {
            "vision_features": source,
            "vision_mask": mask,
            "vision_pos_enc": positions,
            "backbone_fpn": features,
        }

    def forward_text(
        self,
        captions: list[str],
        input_boxes: list[object] | None = None,
        additional_text: list[str] | None = None,
        device: torch.device | str | None = "cuda",
    ) -> BackboneOutput:
        """Return empty language tensors for vision-only use cases."""
        del input_boxes, additional_text
        batch_size = len(captions)
        return {
            "language_features": torch.zeros((0, batch_size, self.n_features), device=device),
            "language_mask": torch.zeros((batch_size, 0), device=device),
        }


class TriHeadVisionOnly(VisionOnly):
    """Visual-only wrapper for a :class:`Sam3TriViTDetNeck`."""

    def __init__(
        self,
        visual: Sam3TriViTDetNeck,
        n_features: int,
        forward_in_chunk_for_eval: bool = False,
        eval_chunk_size: int = 4,
        eval_cast_to_cpu: bool = False,
        scalp: int = 0,
        compile_mode: str | None = None,
        compile_extra_args: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a visual-only tri-head wrapper."""
        super().__init__(
            visual=visual,
            n_features=n_features,
            forward_in_chunk_for_eval=forward_in_chunk_for_eval,
            eval_chunk_size=eval_chunk_size,
            eval_cast_to_cpu=eval_cast_to_cpu,
            scalp=scalp,
            compile_mode=compile_mode,
            compile_extra_args=compile_extra_args,
        )
        if not isinstance(self.vision_backbone, Sam3TriViTDetNeck):
            raise TypeError("TriHeadVisionOnly requires Sam3TriViTDetNeck")

    def forward_image(
        self,
        samples: Tensor,
        *,
        need_sam3_out: bool = True,
        need_interactive_out: bool = True,
        need_propagation_out: bool = True,
    ) -> BackboneOutput:
        """Return requested branches from a tri-neck without a language encoder."""
        self._compile()
        visual = cast(Sam3TriViTDetNeck, self.vision_backbone)
        (
            sam3_features,
            sam3_positions,
            interactive_features,
            interactive_positions,
            propagation_features,
            propagation_positions,
        ) = visual(
            samples,
            need_sam3_out=need_sam3_out,
            need_interactive_out=need_interactive_out,
            need_propagation_out=need_propagation_out,
        )
        if self.scalp > 0:
            sam3_features, sam3_positions = (
                sam3_features[: -self.scalp],
                sam3_positions[: -self.scalp],
            )
            interactive_features, interactive_positions = (
                interactive_features[: -self.scalp],
                interactive_positions[: -self.scalp],
            )
            propagation_features, propagation_positions = (
                propagation_features[: -self.scalp],
                propagation_positions[: -self.scalp],
            )
        output: BackboneOutput = {}
        if need_sam3_out:
            last = sam3_features[-1]
            output.update(
                {
                    "vision_features": last.tensors,
                    "vision_mask": last.mask,
                    "vision_pos_enc": sam3_positions,
                    "backbone_fpn": sam3_features,
                }
            )
        if need_interactive_out:
            last = interactive_features[-1]
            output["interactive"] = {
                "vision_features": last.tensors,
                "vision_mask": last.mask,
                "vision_pos_enc": interactive_positions,
                "backbone_fpn": interactive_features,
            }
        if need_propagation_out:
            last = propagation_features[-1]
            output["sam2_backbone_out"] = {
                "vision_features": last.tensors,
                "vision_mask": last.mask,
                "vision_pos_enc": propagation_positions,
                "backbone_fpn": propagation_features,
            }
        return output
