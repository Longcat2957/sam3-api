# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/model/sam3_image.py.
# Adapted code remains subject to the SAM License distributed with this service.

"""Non-interactive SAM 3 image grounding graph.

``Sam3Image`` is the checkpoint-owning detector shell.  It combines cached
visual features, text tokens, optional geometric box prompts, the detector
encoder/decoder, and the mask head.  Training, matcher, video, and SAM 1
interactive-predictor paths from the reference implementation are deliberately
excluded; this module is the image grounding path used by the service.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict, cast

import torch
from torch import Tensor, nn

from .core.act_ckpt import activation_ckpt_wrapper
from .core.box_ops import box_cxcywh_to_xyxy
from .core.data import FindStage, NestedTensor
from .core.decoder import TransformerDecoder
from .core.encoder import TransformerEncoderFusion
from .core.geometry import Prompt, SequenceGeometryEncoder
from .core.model_misc import DotProductScoring, TransformerWrapper, inverse_sigmoid
from .core.segmentation import SegmentationHead
from .interactive import StaticInteractiveImageSAM
from .vl_backbone import SAM3VLBackbone


class ImageBackboneOutput(TypedDict):
    """The visual/text tensors retained between image grounding calls.

    ``backbone_fpn`` remains batch-first ``[B, C, H, W]`` because the mask
    head consumes it directly.  The detector receives a sequence-first view
    created by :meth:`Sam3Image._get_img_feats`.
    """

    vision_features: Tensor
    vision_pos_enc: list[Tensor]
    backbone_fpn: list[Tensor | NestedTensor]
    sam2_backbone_out: object | None
    language_features: NotRequired[Tensor]
    language_mask: NotRequired[Tensor]
    language_embeds: NotRequired[Tensor]
    id_mapping: NotRequired[Tensor]


type GroundingOutput = dict[str, object]


@dataclass(slots=True)
class _EncoderOutput:
    """Typed detector-memory records passed from fusion encoder to decoder."""

    encoder_hidden_states: Tensor
    pos_embed: Tensor
    padding_mask: Tensor | None
    level_start_index: Tensor
    spatial_shapes: Tensor
    valid_ratios: Tensor
    vis_feat_sizes: list[tuple[int, int]]
    prompt_before_enc: Tensor
    prompt_after_enc: Tensor
    prompt_mask: Tensor

    def as_mapping(self) -> GroundingOutput:
        """Expose the native dictionary layout stored in ``prev_encoder_out``."""
        return {
            "encoder_hidden_states": self.encoder_hidden_states,
            "pos_embed": self.pos_embed,
            "padding_mask": self.padding_mask,
            "level_start_index": self.level_start_index,
            "spatial_shapes": self.spatial_shapes,
            "valid_ratios": self.valid_ratios,
            "vis_feat_sizes": self.vis_feat_sizes,
            "prompt_before_enc": self.prompt_before_enc,
            "prompt_after_enc": self.prompt_after_enc,
            "prompt_mask": self.prompt_mask,
        }


def _update_out(
    out: GroundingOutput,
    out_name: str,
    out_value: Tensor,
    *,
    auxiliary: bool = True,
    update_aux: bool = True,
) -> None:
    """Store a final decoder tensor and, only during training, auxiliaries.

    The native decoder returns layer-first tensors.  Evaluation consumes the
    final layer; retaining this helper preserves the same key names and makes
    the non-interactive shell safe if a caller inspects intermediate outputs.
    """
    out[out_name] = out_value[-1] if auxiliary else out_value
    if not auxiliary or not update_aux:
        return
    existing = out.get("aux_outputs")
    if existing is None:
        auxiliary_outputs: list[GroundingOutput] = [{} for _ in range(len(out_value) - 1)]
        out["aux_outputs"] = auxiliary_outputs
    elif isinstance(existing, list):
        auxiliary_outputs = cast(list[GroundingOutput], existing)
    else:
        raise TypeError("aux_outputs must be a list of output mappings")
    if len(auxiliary_outputs) != len(out_value) - 1:
        raise AssertionError("auxiliary output count must match decoder layer count")
    for auxiliary_output, auxiliary_value in zip(auxiliary_outputs, out_value[:-1], strict=True):
        auxiliary_output[out_name] = auxiliary_value


class Sam3Image(nn.Module):
    """Checkpoint-compatible SAM 3 detector and instance-mask inference graph.

    Module attribute names intentionally follow the reference checkpoint:
    ``backbone``, ``geometry_encoder``, ``transformer``,
    ``segmentation_head``, and ``dot_prod_scoring``.  The public
    :meth:`forward_grounding` accepts cached backbone output so one image
    embedding can serve multiple prompts without recomputing the ViT.
    """

    TEXT_ID_FOR_TEXT = 0
    TEXT_ID_FOR_VISUAL = 1
    TEXT_ID_FOR_GEOMETRIC = 2

    def __init__(
        self,
        backbone: SAM3VLBackbone,
        transformer: TransformerWrapper,
        input_geometry_encoder: SequenceGeometryEncoder,
        segmentation_head: SegmentationHead | None = None,
        num_feature_levels: int = 1,
        o2m_mask_predict: bool = True,
        dot_prod_scoring: DotProductScoring | None = None,
        use_instance_query: bool = True,
        multimask_output: bool = True,
        use_act_checkpoint_seg_head: bool = True,
        interactivity_in_encoder: bool = True,
        matcher: object | None = None,
        use_dot_prod_scoring: bool = True,
        supervise_joint_box_scores: bool = False,
        detach_presence_in_joint_score: bool = False,
        separate_scorer_for_instance: bool = False,
        num_interactive_steps_val: int = 0,
        inst_interactive_predictor: object | None = None,
        **_: object,
    ) -> None:
        """Assemble the native image detector hierarchy without training paths.

        ``backbone`` supplies visual/text tokens, ``transformer`` supplies the
        detector fusion encoder and iterative box decoder, and
        ``input_geometry_encoder`` turns normalized geometric prompts into
        tokens.  ``segmentation_head`` may be omitted for a detection-only
        graph, although the cached predictor requires masks.  The remaining
        parameters retain their native construction defaults so a builder can
        instantiate the hierarchy required by the checkpoint.
        """
        super().__init__()
        if num_feature_levels <= 0:
            raise ValueError("num_feature_levels must be positive")
        if inst_interactive_predictor is not None:
            raise NotImplementedError(
                "SAM 1 interactive prediction is outside the image grounding core"
            )
        if transformer.decoder is None:
            raise ValueError("the SAM 3 image model requires a detector decoder")

        # Keep these exact names: their descendants form the ``detector.*``
        # state-dict paths in native ``sam3.pt``.
        self.backbone = backbone
        self.geometry_encoder = input_geometry_encoder
        self.transformer = transformer
        self.hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.segmentation_head = segmentation_head
        self.o2m_mask_predict = o2m_mask_predict
        self.use_act_checkpoint_seg_head = use_act_checkpoint_seg_head
        self.interactivity_in_encoder = interactivity_in_encoder
        self.matcher = matcher
        self.num_interactive_steps_val = num_interactive_steps_val
        self.use_dot_prod_scoring = use_dot_prod_scoring

        self.dot_prod_scoring: DotProductScoring | None = dot_prod_scoring
        self.instance_dot_prod_scoring: DotProductScoring | None = None
        self.class_embed: nn.Linear | None = None
        self.instance_class_embed: nn.Linear | None = None
        if use_dot_prod_scoring:
            if dot_prod_scoring is None:
                raise ValueError("dot_prod_scoring is required when use_dot_prod_scoring=True")
            if separate_scorer_for_instance:
                self.instance_dot_prod_scoring = deepcopy(dot_prod_scoring)
        else:
            self.class_embed = nn.Linear(self.hidden_dim, 1)
            if separate_scorer_for_instance:
                self.instance_class_embed = deepcopy(self.class_embed)

        self.supervise_joint_box_scores = supervise_joint_box_scores
        self.detach_presence_in_joint_score = detach_presence_in_joint_score
        decoder = self._decoder()
        if decoder.num_o2m_queries != (decoder.num_queries if decoder.dac else 0):
            raise ValueError("decoder O2M query count does not match its DAC setting")
        self.dac = decoder.dac
        self.use_instance_query = use_instance_query
        self.multimask_output = multimask_output
        # Preserve the upstream public attribute while intentionally accepting
        # only ``None`` in this non-interactive module.
        self.inst_interactive_predictor = None
        # This stays empty while detector tensors exact-load. The builder then
        # attaches the separately verified static tracker subset, keeping the
        # detector-only state contract unchanged for both image profiles.
        self.interactive_sam: StaticInteractiveImageSAM | None = None
        self._device: torch.device | None = None

    def attach_static_interactive_sam(self, head: StaticInteractiveImageSAM) -> None:
        """Attach one already exact-loaded static image SAM head.

        Attaching after detector loading keeps detector key validation exact.
        As a normal child module, the head follows later model.to(...) calls,
        while the non-interactive image profile retains no added state.
        """
        if self.interactive_sam is not None:
            raise RuntimeError("a static interactive SAM head is already attached")
        self.interactive_sam = head

    @property
    def device(self) -> torch.device:
        """Return the current parameter device and invalidate stale ``to`` caches."""
        if self._device is None:
            parameter = next(self.parameters(), None)
            if parameter is None:
                raise RuntimeError("SAM 3 image model has no parameters to determine its device")
            self._device = parameter.device
        return self._device

    def to(self, *args: Any, **kwargs: Any) -> Sam3Image:
        """Move model tensors and clear the cached device used by predictor calls."""
        self._device = None
        return super().to(*args, **kwargs)

    def _decoder(self) -> TransformerDecoder:
        """Return the detector decoder with a narrow runtime error on bad wiring."""
        decoder = self.transformer.decoder
        if decoder is None:
            raise RuntimeError("SAM 3 image model has no detector decoder")
        return cast(TransformerDecoder, decoder)

    @staticmethod
    def _feature_tensor(feature: Tensor | NestedTensor) -> Tensor:
        """Unwrap the optional nested feature representation used by tri backbones."""
        return feature.tensors if isinstance(feature, NestedTensor) else feature

    def _get_img_feats(
        self,
        backbone_out: ImageBackboneOutput,
        img_ids: Tensor,
    ) -> tuple[ImageBackboneOutput, list[Tensor], list[Tensor], list[tuple[int, int]]]:
        """Select and flatten cached FPN features into ``[HW, B, C]`` sequences.

        A cached image state always contains ``backbone_fpn``.  Unlike the
        video/reference fallback, this image-only path never silently reruns
        the vision encoder when an embedding is missing.
        """
        if img_ids.ndim != 1 or img_ids.dtype != torch.long:
            raise ValueError("img_ids must be a one-dimensional int64 tensor")
        visual_features = backbone_out["backbone_fpn"]
        visual_positions = backbone_out["vision_pos_enc"]
        if (
            len(visual_features) < self.num_feature_levels
            or len(visual_positions) < self.num_feature_levels
        ):
            raise ValueError("cached backbone output has too few feature levels")

        feature_device = self._feature_tensor(visual_features[-1]).device
        selected_ids = img_ids.to(feature_device)
        mapping = backbone_out.get("id_mapping")
        if mapping is not None:
            selected_ids = mapping[selected_ids]
            if bool((selected_ids < 0).any()):
                raise ValueError("cached backbone state does not contain every requested image ID")

        features = visual_features[-self.num_feature_levels :]
        positions = visual_positions[-self.num_feature_levels :]
        vis_feat_sizes = [
            (int(position.shape[-2]), int(position.shape[-1])) for position in positions
        ]
        image_features = [
            self._feature_tensor(feature)[selected_ids].flatten(2).permute(2, 0, 1)
            for feature in features
        ]
        image_positions = [
            position[selected_ids].flatten(2).permute(2, 0, 1) for position in positions
        ]
        return backbone_out, image_features, image_positions, vis_feat_sizes

    def _encode_prompt(
        self,
        backbone_out: ImageBackboneOutput,
        find_input: FindStage,
        geometric_prompt: Prompt,
    ) -> tuple[Tensor, Tensor, ImageBackboneOutput]:
        """Concatenate text and geometry prompt tokens for one grounding pass."""
        if not isinstance(find_input.text_ids, Tensor) or not isinstance(
            find_input.img_ids, Tensor
        ):
            raise TypeError("image grounding requires tensor image and text IDs")
        language_features = backbone_out.get("language_features")
        language_mask = backbone_out.get("language_mask")
        if not isinstance(language_features, Tensor) or not isinstance(language_mask, Tensor):
            raise ValueError("grounding requires text features in the backbone output")

        text_ids = find_input.text_ids.to(language_features.device)
        text_features = language_features[:, text_ids]
        text_masks = language_mask[text_ids]
        backbone_out, image_features, image_positions, vis_feat_sizes = self._get_img_feats(
            backbone_out,
            find_input.img_ids,
        )
        geometry_features, geometry_masks = self.geometry_encoder(
            geo_prompt=geometric_prompt,
            img_feats=image_features,
            img_sizes=vis_feat_sizes,
            img_pos_embeds=image_positions,
        )
        visual_prompt_features = torch.zeros(
            (0, *geometry_features.shape[1:]),
            device=geometry_features.device,
            dtype=geometry_features.dtype,
        )
        visual_prompt_mask = torch.zeros(
            (geometry_masks.shape[0], 0),
            device=geometry_masks.device,
            dtype=geometry_masks.dtype,
        )
        prompt = torch.cat((text_features, geometry_features, visual_prompt_features), dim=0)
        prompt_mask = torch.cat((text_masks, geometry_masks, visual_prompt_mask), dim=1)
        return prompt, prompt_mask, backbone_out

    def _run_encoder(
        self,
        backbone_out: ImageBackboneOutput,
        find_input: FindStage,
        prompt: Tensor,
        prompt_mask: Tensor,
    ) -> tuple[ImageBackboneOutput, _EncoderOutput]:
        """Fuse visual sequences and prompt tokens through the detector encoder."""
        if not isinstance(find_input.img_ids, Tensor):
            raise TypeError("image grounding requires tensor image IDs")
        backbone_out, image_features, image_positions, vis_feat_sizes = self._get_img_feats(
            backbone_out,
            find_input.img_ids,
        )
        encoder = cast(TransformerEncoderFusion, self.transformer.encoder)
        memory = encoder(
            src=image_features.copy(),
            src_key_padding_mask=None,
            src_pos=image_positions.copy(),
            prompt=prompt,
            prompt_pos=torch.zeros_like(prompt),
            prompt_key_padding_mask=prompt_mask,
            feat_sizes=vis_feat_sizes,
        )
        encoded_memory = memory.get("memory")
        position = memory.get("pos_embed")
        level_start_index = memory.get("level_start_index")
        spatial_shapes = memory.get("spatial_shapes")
        valid_ratios = memory.get("valid_ratios")
        prompt_after_encoder = memory.get("memory_text")
        if not all(
            isinstance(value, Tensor)
            for value in (
                encoded_memory,
                position,
                level_start_index,
                spatial_shapes,
                valid_ratios,
                prompt_after_encoder,
            )
        ):
            raise RuntimeError("detector encoder returned an incomplete tensor mapping")
        padding = memory.get("padding_mask")
        if padding is not None and not isinstance(padding, Tensor):
            raise TypeError("detector encoder padding_mask must be a tensor or None")
        return backbone_out, _EncoderOutput(
            encoder_hidden_states=encoded_memory,
            pos_embed=position,
            padding_mask=padding,
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            vis_feat_sizes=vis_feat_sizes,
            prompt_before_enc=prompt,
            prompt_after_enc=prompt_after_encoder,
            prompt_mask=prompt_mask,
        )

    def _run_decoder(
        self,
        encoder_out: _EncoderOutput,
        out: GroundingOutput,
        prompt: Tensor,
        prompt_mask: Tensor,
    ) -> tuple[GroundingOutput, Tensor]:
        """Run iterative box refinement and attach class/box predictions."""
        decoder = self._decoder()
        memory = encoder_out.encoder_hidden_states
        batch_size = memory.shape[1]
        target = decoder.query_embed.weight.unsqueeze(1).repeat(1, batch_size, 1)
        hidden_states, reference_boxes, presence_logits, presence_features = decoder(
            tgt=target,
            memory=memory,
            memory_key_padding_mask=encoder_out.padding_mask,
            pos=encoder_out.pos_embed,
            reference_boxes=None,
            level_start_index=encoder_out.level_start_index,
            spatial_shapes=encoder_out.spatial_shapes,
            valid_ratios=encoder_out.valid_ratios,
            tgt_mask=None,
            memory_text=prompt,
            text_attention_mask=prompt_mask,
            apply_dac=decoder.dac and self.training,
        )
        # Decoder tensors are ``[layer, query, batch, channel]``.  The score,
        # box, and mask heads all use layer/batch/query ordering instead.
        hidden_states = hidden_states.transpose(1, 2)
        reference_boxes = reference_boxes.transpose(1, 2)
        if presence_logits is not None:
            presence_logits = presence_logits.transpose(1, 2)
        out["presence_feats"] = presence_features
        self._update_scores_and_boxes(
            out,
            hidden_states,
            reference_boxes,
            prompt,
            prompt_mask,
            dec_presence_out=presence_logits,
        )
        return out, hidden_states

    def _update_scores_and_boxes(
        self,
        out: GroundingOutput,
        hidden_states: Tensor,
        reference_boxes: Tensor,
        prompt: Tensor,
        prompt_mask: Tensor,
        *,
        dec_presence_out: Tensor | None,
    ) -> None:
        """Score decoder queries against prompts and convert refined boxes to xyxy."""
        decoder = self._decoder()
        apply_dac = decoder.dac and self.training
        number_of_o2o = hidden_states.size(2) // 2 if apply_dac else hidden_states.size(2)
        number_of_o2m = hidden_states.size(2) - number_of_o2o
        if number_of_o2m != (number_of_o2o if apply_dac else 0):
            raise AssertionError("decoder O2M query partition is inconsistent")
        out["queries"] = hidden_states[-1][:, :number_of_o2o]

        if self.use_dot_prod_scoring:
            scorer = self.dot_prod_scoring
            if scorer is None:
                raise AssertionError("dot-product scoring was not initialized")
            class_logits = scorer(hidden_states, prompt, prompt_mask)
        else:
            if self.class_embed is None:
                raise AssertionError("linear class scoring was not initialized")
            class_logits = self.class_embed(hidden_states)

        box_offsets = decoder.bbox_embed(hidden_states)
        boxes_cxcywh = (inverse_sigmoid(reference_boxes) + box_offsets).sigmoid()
        boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh)
        if dec_presence_out is not None:
            _update_out(out, "presence_logit_dec", dec_presence_out, update_aux=self.training)
        if self.supervise_joint_box_scores:
            if dec_presence_out is None:
                raise AssertionError("joint box scores require decoder presence logits")
            presence_probability = dec_presence_out.clone().sigmoid()
            if self.detach_presence_in_joint_score:
                presence_probability = presence_probability.detach()
            class_logits = inverse_sigmoid(
                class_logits.sigmoid() * presence_probability.unsqueeze(2)
            ).clamp(min=-10.0, max=10.0)

        _update_out(
            out,
            "pred_logits",
            class_logits[:, :, :number_of_o2o],
            update_aux=self.training,
        )
        _update_out(
            out,
            "pred_boxes",
            boxes_cxcywh[:, :, :number_of_o2o],
            update_aux=self.training,
        )
        _update_out(
            out,
            "pred_boxes_xyxy",
            boxes_xyxy[:, :, :number_of_o2o],
            update_aux=self.training,
        )

    def _run_segmentation_heads(
        self,
        out: GroundingOutput,
        backbone_out: ImageBackboneOutput,
        image_ids: Tensor,
        encoder_out: _EncoderOutput,
        prompt: Tensor,
        prompt_mask: Tensor,
        hidden_states: Tensor,
    ) -> None:
        """Predict query masks from cached FPN tensors when the head is enabled."""
        if self.segmentation_head is None:
            return
        decoder = self._decoder()
        apply_dac = decoder.dac and self.training
        number_of_o2o = hidden_states.size(2) // 2 if apply_dac else hidden_states.size(2)
        number_of_o2m = hidden_states.size(2) - number_of_o2o
        object_queries = (
            hidden_states if self.o2m_mask_predict else hidden_states[:, :, :number_of_o2o]
        )
        segmentation_outputs = cast(
            dict[str, Tensor | None],
            activation_ckpt_wrapper(self.segmentation_head)(
                backbone_feats=backbone_out["backbone_fpn"],
                obj_queries=object_queries,
                image_ids=image_ids,
                encoder_hidden_states=encoder_out.encoder_hidden_states,
                prompt=prompt,
                prompt_mask=prompt_mask,
                act_ckpt_enable=self.training and self.use_act_checkpoint_seg_head,
            ),
        )
        for key, value in segmentation_outputs.items():
            if value is None:
                continue
            if key in self.segmentation_head.instance_keys:
                _update_out(out, key, value[:, :number_of_o2o], auxiliary=False)
                if self.o2m_mask_predict and number_of_o2m > 0:
                    _update_out(out, f"{key}_o2m", value[:, number_of_o2o:], auxiliary=False)
            else:
                out[key] = value

    def _get_dummy_prompt(self, num_prompts: int = 1) -> Prompt:
        """Return a zero-length geometry prompt with a valid batch dimension."""
        if num_prompts <= 0:
            raise ValueError("num_prompts must be positive")
        device = self.device
        return Prompt(
            box_embeddings=torch.zeros(0, num_prompts, 4, device=device),
            box_mask=torch.zeros(num_prompts, 0, device=device, dtype=torch.bool),
        )

    def forward_grounding(
        self,
        backbone_out: ImageBackboneOutput,
        find_input: FindStage,
        find_target: object | None,
        geometric_prompt: Prompt,
        **_: object,
    ) -> GroundingOutput:
        """Ground one cached image batch against text and optional box prompts.

        Args:
            backbone_out: Cached FPN plus freshly encoded language tensors.
            find_input: Image/text index vectors, normally ``[0]`` for a
                single cached image and a single prompt.
            find_target: Retained for native call compatibility; unused by
                inference.
            geometric_prompt: Normalized positive/negative box prompt tokens.

        Returns:
            Native detector output keys including normalized ``pred_boxes``,
            ``pred_logits``, and ``pred_masks`` when a segmentation head exists.
        """
        del find_target
        if self.training:
            raise RuntimeError(
                "Sam3Image.forward_grounding is inference-only; call model.eval() first"
            )
        if not isinstance(find_input.img_ids, Tensor):
            raise TypeError("image grounding requires tensor image IDs")
        prompt, prompt_mask, updated_backbone = self._encode_prompt(
            backbone_out,
            find_input,
            geometric_prompt,
        )
        updated_backbone, encoder_out = self._run_encoder(
            updated_backbone,
            find_input,
            prompt,
            prompt_mask,
        )
        out: GroundingOutput = {
            "encoder_hidden_states": encoder_out.encoder_hidden_states,
            "prev_encoder_out": {
                "encoder_out": encoder_out.as_mapping(),
                "backbone_out": updated_backbone,
            },
        }
        out, hidden_states = self._run_decoder(encoder_out, out, prompt, prompt_mask)
        # ``_get_img_feats`` may select a compacted visual-cache index through
        # ``id_mapping``.  The segmentation head reads the unflattened FPN, so
        # it must receive that same compacted index rather than the caller's
        # original image ID.  Cached single-image inference normally has no
        # mapping, but retaining this upstream invariant keeps the shell safe
        # for a future batched cache implementation.
        segmentation_image_ids = find_input.img_ids
        id_mapping = updated_backbone.get("id_mapping")
        if isinstance(id_mapping, Tensor):
            segmentation_image_ids = id_mapping[segmentation_image_ids.to(id_mapping.device)]
            if bool((segmentation_image_ids < 0).any()):
                raise ValueError("cached backbone state does not contain every requested image ID")
        self._run_segmentation_heads(
            out,
            updated_backbone,
            segmentation_image_ids,
            encoder_out,
            prompt,
            prompt_mask,
            hidden_states,
        )
        return out
