# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
#
# Adapted from facebookresearch/sam3 at commit
# 46957e47805eaa273f4aa7bbbd25a88bca9108ce, sam3/sam/{common,prompt_encoder,
# mask_decoder,transformer}.py. Adapted code remains subject to the SAM License
# distributed with this service.

"""Native static SAM prompt and mask-decoder blocks.

The detector graph produces a cached visual embedding. This module is the
small, independent interactive branch that turns point, box, and previous-mask
prompts into low-resolution mask logits. Its two top-level attributes are
deliberately named sam_prompt_encoder and sam_mask_decoder so their state
dictionary is an exact subset of the native tracker checkpoint.

This is a model block only: it owns neither image decoding nor HTTP/session
state. A caller may cache image_embeddings and
project_high_res_features(...) across repeated prompt refinements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from sam3_api.model.core.common import LayerNorm2d, MLPBlock

type PointPrompts = tuple[Tensor, Tensor]
"""Point coordinates and labels in native SAM image-pixel coordinates."""

type HighResolutionFeatures = tuple[Tensor, Tensor]
"""Projected stride-4 and stride-2 feature maps consumed by the mask decoder."""


def merge_boxes_as_point_prompts(
    points: PointPrompts | None,
    boxes: Tensor | None,
) -> PointPrompts | None:
    """Match upstream box handling by prepending labels 2/3 to sparse points."""
    if boxes is None:
        return points
    box_coordinates = boxes.reshape(-1, 2, 2)
    box_labels = torch.tensor([[2, 3]], dtype=torch.long, device=boxes.device).repeat(
        boxes.size(0),
        1,
    )
    if points is None:
        return box_coordinates, box_labels
    point_coordinates, point_labels = points
    if point_coordinates.size(0) != boxes.size(0):
        raise ValueError("point and box prompt batches must match")
    return (
        torch.cat((box_coordinates, point_coordinates), dim=1),
        torch.cat((box_labels, point_labels), dim=1),
    )


@dataclass(frozen=True, slots=True)
class StaticInteractiveSAMConfig:
    """Spatial contract for the checkpoint-compatible static SAM head.

    The checkpoint has no spatially shaped trainable tensors, which makes the
    smaller dimensions useful for CPU smoke tests. Production must retain the
    native 72 x 72 embedding grid for a 1008 x 1008 model image.
    """

    image_embedding_size: tuple[int, int] = (72, 72)
    input_image_size: tuple[int, int] = (1008, 1008)
    multiplex: bool = False

    def __post_init__(self) -> None:
        """Reject spatial layouts that cannot originate from the native stride-14 backbone."""
        if any(dimension <= 0 for dimension in self.image_embedding_size):
            raise ValueError("image_embedding_size dimensions must be positive")
        if any(dimension <= 0 for dimension in self.input_image_size):
            raise ValueError("input_image_size dimensions must be positive")
        expected_input_size = tuple(dimension * 14 for dimension in self.image_embedding_size)
        if self.input_image_size != expected_input_size:
            raise ValueError(
                "input_image_size must equal image_embedding_size multiplied by native stride 14"
            )


DEFAULT_STATIC_INTERACTIVE_SAM_CONFIG = StaticInteractiveSAMConfig()
"""The fixed spatial layout used by the supplied SAM 3 checkpoint."""


@dataclass(frozen=True, slots=True)
class InteractiveMaskOutput:
    """Low-resolution predictions emitted by one static SAM prompt update."""

    low_res_masks: Tensor
    iou_predictions: Tensor
    mask_tokens: Tensor
    object_score_logits: Tensor


class PositionEmbeddingRandom(nn.Module):
    """Random Fourier position embedding used by SAM point and dense prompts."""

    def __init__(self, num_pos_feats: int = 64, scale: float | None = None) -> None:
        """Create the checkpoint-visible Gaussian frequency matrix."""
        super().__init__()
        effective_scale = 1.0 if scale is None or scale <= 0.0 else scale
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            effective_scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: Tensor) -> Tensor:
        """Encode coordinates normalized to the unit square."""
        normalized = 2.0 * coords - 1.0
        matrix = cast(Tensor, self.positional_encoding_gaussian_matrix)
        projected = normalized @ matrix
        angles = 2.0 * torch.pi * projected
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)

    def forward(self, size: tuple[int, int]) -> Tensor:
        """Return a dense channel-first positional encoding for one grid size."""
        height, width = size
        matrix = cast(Tensor, self.positional_encoding_gaussian_matrix)
        grid = torch.ones((height, width), device=matrix.device, dtype=torch.float32)
        y_embed = (grid.cumsum(dim=0) - 0.5) / height
        x_embed = (grid.cumsum(dim=1) - 0.5) / width
        encoded = self._pe_encoding(torch.stack((x_embed, y_embed), dim=-1))
        return encoded.permute(2, 0, 1)

    def forward_with_coords(self, coords_input: Tensor, image_size: tuple[int, int]) -> Tensor:
        """Encode batched native image-pixel coordinates."""
        coordinates = coords_input.clone()
        coordinates[..., 0] = coordinates[..., 0] / image_size[1]
        coordinates[..., 1] = coordinates[..., 1] / image_size[0]
        return self._pe_encoding(coordinates.to(torch.float32))


class PromptEncoder(nn.Module):
    """Turn sparse point/box prompts and dense prior masks into SAM embeddings."""

    def __init__(
        self,
        *,
        embed_dim: int,
        image_embedding_size: tuple[int, int],
        input_image_size: tuple[int, int],
        mask_in_chans: int,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        """Build the checkpoint-compatible prompt hierarchy."""
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)

        self.num_point_embeddings = 4
        self.point_embeddings = nn.ModuleList(
            [nn.Embedding(1, embed_dim) for _ in range(self.num_point_embeddings)]
        )
        self.not_a_point_embed = nn.Embedding(1, embed_dim)

        self.mask_input_size = (
            4 * image_embedding_size[0],
            4 * image_embedding_size[1],
        )
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4),
            activation(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans),
            activation(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, embed_dim)

    def _point_embedding(self, index: int) -> nn.Embedding:
        """Return one typed learned point/corner embedding."""
        return cast(nn.Embedding, self.point_embeddings[index])

    def get_dense_pe(self) -> Tensor:
        """Return the [1, channels, height, width] image positional encoding."""
        return self.pe_layer.forward(self.image_embedding_size).unsqueeze(0)

    def _embed_points(self, points: Tensor, labels: Tensor, *, pad: bool) -> Tensor:
        """Embed native positive, negative, padding, and box-corner point labels."""
        centered_points = points + 0.5
        effective_labels = labels
        if pad:
            padding_point = torch.zeros(
                (centered_points.shape[0], 1, 2),
                device=centered_points.device,
                dtype=centered_points.dtype,
            )
            padding_label = -torch.ones(
                (labels.shape[0], 1),
                device=labels.device,
                dtype=labels.dtype,
            )
            centered_points = torch.cat((centered_points, padding_point), dim=1)
            effective_labels = torch.cat((labels, padding_label), dim=1)

        point_embedding = self.pe_layer.forward_with_coords(
            centered_points,
            self.input_image_size,
        )
        point_embedding = torch.where(
            (effective_labels == -1).unsqueeze(-1),
            torch.zeros_like(point_embedding) + self.not_a_point_embed.weight,
            point_embedding,
        )
        point_embedding = torch.where(
            (effective_labels == 0).unsqueeze(-1),
            point_embedding + self._point_embedding(0).weight,
            point_embedding,
        )
        point_embedding = torch.where(
            (effective_labels == 1).unsqueeze(-1),
            point_embedding + self._point_embedding(1).weight,
            point_embedding,
        )
        point_embedding = torch.where(
            (effective_labels == 2).unsqueeze(-1),
            point_embedding + self._point_embedding(2).weight,
            point_embedding,
        )
        return torch.where(
            (effective_labels == 3).unsqueeze(-1),
            point_embedding + self._point_embedding(3).weight,
            point_embedding,
        )

    def _embed_boxes(self, boxes: Tensor) -> Tensor:
        """Embed [batch, x0, y0, x1, y1] box corners in image-pixel coordinates."""
        centered_boxes = boxes + 0.5
        coordinates = centered_boxes.reshape(-1, 2, 2)
        corner_embedding = self.pe_layer.forward_with_coords(coordinates, self.input_image_size)
        corner_embedding[:, 0, :] += self._point_embedding(2).weight
        corner_embedding[:, 1, :] += self._point_embedding(3).weight
        return corner_embedding

    def _embed_masks(self, masks: Tensor) -> Tensor:
        """Downscale prior mask logits to the visual embedding grid."""
        return cast(Tensor, self.mask_downscaling(masks))

    @staticmethod
    def _get_batch_size(
        points: PointPrompts | None,
        boxes: Tensor | None,
        masks: Tensor | None,
    ) -> int:
        """Infer output batch size using the same precedence as the reference implementation."""
        if points is not None:
            return points[0].shape[0]
        if boxes is not None:
            return boxes.shape[0]
        if masks is not None:
            return masks.shape[0]
        return 1

    def _get_device(self) -> torch.device:
        """Return the parameter device used for empty sparse-prompt tensors."""
        return self._point_embedding(0).weight.device

    def forward(
        self,
        points: PointPrompts | None,
        boxes: Tensor | None,
        masks: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Encode all supplied prompt modalities into sparse and dense embeddings."""
        batch_size = self._get_batch_size(points, boxes, masks)
        sparse_embeddings = torch.empty(
            (batch_size, 0, self.embed_dim),
            device=self._get_device(),
            dtype=self._point_embedding(0).weight.dtype,
        )
        if points is not None:
            coordinates, labels = points
            point_embeddings = self._embed_points(coordinates, labels, pad=boxes is None)
            sparse_embeddings = torch.cat((sparse_embeddings, point_embeddings), dim=1)
        if boxes is not None:
            box_embeddings = self._embed_boxes(boxes)
            sparse_embeddings = torch.cat((sparse_embeddings, box_embeddings), dim=1)

        if masks is not None:
            dense_embeddings = self._embed_masks(masks)
        else:
            dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                batch_size,
                -1,
                self.image_embedding_size[0],
                self.image_embedding_size[1],
            )
        return sparse_embeddings, dense_embeddings


class Attention(nn.Module):
    """SAM two-way-transformer attention with checkpoint-compatible projections."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        *,
        downsample_rate: int = 1,
        dropout: float = 0.0,
        kv_in_dim: int | None = None,
    ) -> None:
        """Create Q/K/V and output projections used by one attention edge."""
        super().__init__()
        if downsample_rate <= 0 or embedding_dim % downsample_rate:
            raise ValueError("embedding_dim must be divisible by a positive downsample_rate")
        self.embedding_dim = embedding_dim
        self.kv_in_dim = embedding_dim if kv_in_dim is None else kv_in_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        if self.internal_dim % num_heads:
            raise ValueError("num_heads must divide the attention internal dimension")

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(self.kv_in_dim, self.internal_dim)
        self.v_proj = nn.Linear(self.kv_in_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)
        self.dropout_p = dropout

    @staticmethod
    def _separate_heads(x: Tensor, num_heads: int) -> Tensor:
        """Convert [batch, tokens, channels] to [batch, heads, tokens, channels/head]."""
        batch_size, token_count, channels = x.shape
        return x.reshape(batch_size, token_count, num_heads, channels // num_heads).transpose(1, 2)

    @staticmethod
    def _recombine_heads(x: Tensor) -> Tensor:
        """Convert [batch, heads, tokens, channels/head] back to token-major layout."""
        batch_size, num_heads, token_count, channels_per_head = x.shape
        return x.transpose(1, 2).reshape(batch_size, token_count, num_heads * channels_per_head)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """Apply projected scaled-dot-product attention."""
        query = self._separate_heads(self.q_proj(q), self.num_heads)
        key = self._separate_heads(self.k_proj(k), self.num_heads)
        value = self._separate_heads(self.v_proj(v), self.num_heads)
        dropout_probability = self.dropout_p if self.training else 0.0
        attended = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=dropout_probability,
        )
        return cast(Tensor, self.out_proj(self._recombine_heads(attended)))


class TwoWayAttentionBlock(nn.Module):
    """One sparse-to-image and image-to-sparse refinement layer."""

    def __init__(
        self,
        *,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int = 2048,
        activation: type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
    ) -> None:
        """Build the four attention/MLP sublayers in checkpoint order."""
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.cross_attn_token_to_image = Attention(
            embedding_dim,
            num_heads,
            downsample_rate=attention_downsample_rate,
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = MLPBlock(embedding_dim, mlp_dim, activation)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention(
            embedding_dim,
            num_heads,
            downsample_rate=attention_downsample_rate,
        )
        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        query_pe: Tensor,
        key_pe: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Refine sparse prompt tokens against flattened image tokens."""
        if self.skip_first_layer_pe:
            queries = self.self_attn.forward(queries, queries, queries)
        else:
            query_with_pe = queries + query_pe
            queries = queries + self.self_attn.forward(
                query_with_pe,
                query_with_pe,
                queries,
            )
        queries = cast(Tensor, self.norm1(queries))

        query_with_pe = queries + query_pe
        key_with_pe = keys + key_pe
        queries = queries + self.cross_attn_token_to_image.forward(
            query_with_pe,
            key_with_pe,
            keys,
        )
        queries = cast(Tensor, self.norm2(queries))

        queries = queries + self.mlp.forward(queries)
        queries = cast(Tensor, self.norm3(queries))

        query_with_pe = queries + query_pe
        key_with_pe = keys + key_pe
        keys = keys + self.cross_attn_image_to_token.forward(
            key_with_pe,
            query_with_pe,
            queries,
        )
        return queries, cast(Tensor, self.norm4(keys))


class TwoWayTransformer(nn.Module):
    """The two-layer SAM transformer that couples prompt and image tokens."""

    def __init__(
        self,
        *,
        depth: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
    ) -> None:
        """Build the attention stack and final token-to-image attention."""
        super().__init__()
        if depth <= 0:
            raise ValueError("two-way transformer depth must be positive")
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layers = nn.ModuleList(
            [
                TwoWayAttentionBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=index == 0,
                )
                for index in range(depth)
            ]
        )
        self.final_attn_token_to_image = Attention(
            embedding_dim,
            num_heads,
            downsample_rate=attention_downsample_rate,
        )
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        image_embedding: Tensor,
        image_pe: Tensor,
        point_embedding: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return refined prompt tokens and flattened image tokens."""
        batch_size, channels, height, width = image_embedding.shape
        image_tokens = image_embedding.flatten(2).permute(0, 2, 1)
        image_position_tokens = image_pe.flatten(2).permute(0, 2, 1)
        queries = point_embedding
        keys = image_tokens

        for module in self.layers:
            layer = cast(TwoWayAttentionBlock, module)
            queries, keys = layer.forward(
                queries=queries,
                keys=keys,
                query_pe=point_embedding,
                key_pe=image_position_tokens,
            )

        query_with_pe = queries + point_embedding
        key_with_pe = keys + image_position_tokens
        queries = queries + self.final_attn_token_to_image.forward(
            query_with_pe,
            key_with_pe,
            keys,
        )
        queries = cast(Tensor, self.norm_final_attn(queries))
        if channels != self.embedding_dim or height <= 0 or width <= 0 or batch_size <= 0:
            raise RuntimeError("invalid image embedding shape reached the two-way transformer")
        return queries, keys


class MLP(nn.Module):
    """Checkpoint-compatible linear stack used by mask hypernetworks and scores."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        *,
        sigmoid_output: bool = False,
    ) -> None:
        """Create layers named layers.0 through layers.N without a wrapper projection."""
        super().__init__()
        if num_layers <= 0:
            raise ValueError("MLP must contain at least one layer")
        self.num_layers = num_layers
        hidden_dimensions = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(source, destination)
            for source, destination in zip(
                [input_dim, *hidden_dimensions],
                [*hidden_dimensions, output_dim],
                strict=True,
            )
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x: Tensor) -> Tensor:
        """Apply ReLU between each linear layer and an optional final sigmoid."""
        output = x
        for index, module in enumerate(self.layers):
            layer = cast(nn.Linear, module)
            if index < self.num_layers - 1:
                output = functional.relu(layer(output))
            else:
                output = layer(output)
        return torch.sigmoid(output) if self.sigmoid_output else output


class MaskDecoder(nn.Module):
    """Decode prompt-conditioned masks from one cached visual embedding."""

    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: TwoWayTransformer,
        num_multimask_outputs: int = 3,
        activation: type[nn.Module] = nn.GELU,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
        use_high_res_features: bool = False,
        iou_prediction_use_sigmoid: bool = False,
        dynamic_multimask_via_stability: bool = False,
        dynamic_multimask_stability_delta: float = 0.05,
        dynamic_multimask_stability_thresh: float = 0.98,
        pred_obj_scores: bool = False,
        pred_obj_scores_mlp: bool = False,
        use_multimask_token_for_obj_ptr: bool = False,
    ) -> None:
        """Build output tokens, upscaler, mask hypernetworks, and score heads."""
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer
        self.num_multimask_outputs = num_multimask_outputs
        self.iou_token = nn.Embedding(1, transformer_dim)
        self.num_mask_tokens = num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)

        self.pred_obj_scores = pred_obj_scores
        self.obj_score_token: nn.Embedding | None = None
        if pred_obj_scores:
            self.obj_score_token = nn.Embedding(1, transformer_dim)
        self.use_multimask_token_for_obj_ptr = use_multimask_token_for_obj_ptr

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(
                transformer_dim // 4,
                transformer_dim // 8,
                kernel_size=2,
                stride=2,
            ),
            activation(),
        )
        self.use_high_res_features = use_high_res_features
        self.conv_s0: nn.Conv2d | None = None
        self.conv_s1: nn.Conv2d | None = None
        if use_high_res_features:
            self.conv_s0 = nn.Conv2d(transformer_dim, transformer_dim // 8, kernel_size=1)
            self.conv_s1 = nn.Conv2d(transformer_dim, transformer_dim // 4, kernel_size=1)

        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLP(transformer_dim, transformer_dim, transformer_dim // 8, 3)
                for _ in range(self.num_mask_tokens)
            ]
        )
        self.iou_prediction_head = MLP(
            transformer_dim,
            iou_head_hidden_dim,
            self.num_mask_tokens,
            iou_head_depth,
            sigmoid_output=iou_prediction_use_sigmoid,
        )
        self.pred_obj_score_head: MLP | nn.Linear | None = None
        if pred_obj_scores:
            self.pred_obj_score_head = nn.Linear(transformer_dim, 1)
            if pred_obj_scores_mlp:
                self.pred_obj_score_head = MLP(transformer_dim, transformer_dim, 1, 3)

        self.dynamic_multimask_via_stability = dynamic_multimask_via_stability
        self.dynamic_multimask_stability_delta = dynamic_multimask_stability_delta
        self.dynamic_multimask_stability_thresh = dynamic_multimask_stability_thresh

    def forward(
        self,
        *,
        image_embeddings: Tensor,
        image_pe: Tensor,
        sparse_prompt_embeddings: Tensor,
        dense_prompt_embeddings: Tensor,
        multimask_output: bool,
        repeat_image: bool,
        high_res_features: HighResolutionFeatures | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Predict selected masks, their quality, SAM tokens, and object presence logits."""
        masks, iou_predictions, mask_tokens_out, object_score_logits = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            repeat_image=repeat_image,
            high_res_features=high_res_features,
        )

        if multimask_output:
            selected_masks = masks[:, 1:, :, :]
            selected_iou_predictions = iou_predictions[:, 1:]
        elif self.dynamic_multimask_via_stability and not self.training:
            selected_masks, selected_iou_predictions = self._dynamic_multimask_via_stability(
                masks,
                iou_predictions,
            )
        else:
            selected_masks = masks[:, :1, :, :]
            selected_iou_predictions = iou_predictions[:, :1]

        if multimask_output and self.use_multimask_token_for_obj_ptr:
            selected_tokens = mask_tokens_out[:, 1:]
        else:
            selected_tokens = mask_tokens_out[:, :1]
        return selected_masks, selected_iou_predictions, selected_tokens, object_score_logits

    def predict_masks(
        self,
        *,
        image_embeddings: Tensor,
        image_pe: Tensor,
        sparse_prompt_embeddings: Tensor,
        dense_prompt_embeddings: Tensor,
        repeat_image: bool,
        high_res_features: HighResolutionFeatures | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run the two-way transformer and mask hypernetworks before mask selection."""
        offset = 0
        if self.pred_obj_scores:
            if self.obj_score_token is None:
                raise RuntimeError("object-score token is absent from an enabled object-score head")
            output_tokens = torch.cat(
                (self.obj_score_token.weight, self.iou_token.weight, self.mask_tokens.weight),
                dim=0,
            )
            offset = 1
        else:
            output_tokens = torch.cat((self.iou_token.weight, self.mask_tokens.weight), dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        if repeat_image:
            if image_embeddings.size(0) != 1:
                raise ValueError("repeat_image requires exactly one cached image embedding")
            source = torch.repeat_interleave(image_embeddings, tokens.shape[0], dim=0)
        else:
            if image_embeddings.shape[0] != tokens.shape[0]:
                raise ValueError("image and prompt batches must match when repeat_image is false")
            source = image_embeddings
        source = source + dense_prompt_embeddings
        if image_pe.size(0) != 1:
            raise ValueError("image_pe must have a singleton batch dimension")
        positional_source = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        batch_size, channels, height, width = source.shape

        hidden_states, image_tokens = self.transformer.forward(source, positional_source, tokens)
        iou_token_out = hidden_states[:, offset, :]
        mask_tokens_out = hidden_states[
            :,
            offset + 1 : offset + 1 + self.num_mask_tokens,
            :,
        ]

        image_tokens = image_tokens.transpose(1, 2).reshape(batch_size, channels, height, width)
        if self.use_high_res_features:
            if high_res_features is None:
                raise ValueError("high-resolution SAM decoder features are required")
            feature_s0, feature_s1 = high_res_features
            first_deconv = cast(nn.ConvTranspose2d, self.output_upscaling[0])
            first_norm = cast(LayerNorm2d, self.output_upscaling[1])
            first_activation = self.output_upscaling[2]
            second_deconv = cast(nn.ConvTranspose2d, self.output_upscaling[3])
            second_activation = self.output_upscaling[4]
            upscaled_embedding = cast(
                Tensor,
                first_activation(first_norm(first_deconv(image_tokens) + feature_s1)),
            )
            upscaled_embedding = cast(
                Tensor,
                second_activation(second_deconv(upscaled_embedding) + feature_s0),
            )
        else:
            upscaled_embedding = cast(Tensor, self.output_upscaling(image_tokens))

        hypernetwork_inputs = [
            cast(MLP, module).forward(mask_tokens_out[:, index, :])
            for index, module in enumerate(self.output_hypernetworks_mlps)
        ]
        hypernetwork_output = torch.stack(hypernetwork_inputs, dim=1)
        batch_size, channels, height, width = upscaled_embedding.shape
        masks = (
            hypernetwork_output @ upscaled_embedding.reshape(batch_size, channels, height * width)
        ).reshape(batch_size, -1, height, width)

        iou_predictions = self.iou_prediction_head.forward(iou_token_out)
        if self.pred_obj_scores:
            if self.pred_obj_score_head is None:
                raise RuntimeError(
                    "object-score head is absent from an enabled object-score decoder"
                )
            object_score_logits = cast(Tensor, self.pred_obj_score_head(hidden_states[:, 0, :]))
        else:
            object_score_logits = 10.0 * iou_predictions.new_ones(iou_predictions.shape[0], 1)
        return masks, iou_predictions, mask_tokens_out, object_score_logits

    def _get_stability_scores(self, mask_logits: Tensor) -> Tensor:
        """Compute native SAM stability as overlap between two logit thresholds."""
        flattened_logits = mask_logits.flatten(-2)
        delta = self.dynamic_multimask_stability_delta
        inner_area = torch.sum(flattened_logits > delta, dim=-1).float()
        outer_area = torch.sum(flattened_logits > -delta, dim=-1).float()
        return torch.where(outer_area > 0, inner_area / outer_area, 1.0)

    def _dynamic_multimask_via_stability(
        self,
        all_mask_logits: Tensor,
        all_iou_scores: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Choose the best multimask candidate only when the single mask is unstable."""
        multimask_logits = all_mask_logits[:, 1:, :, :]
        multimask_iou_scores = all_iou_scores[:, 1:]
        best_indices = torch.argmax(multimask_iou_scores, dim=-1)
        batch_indices = torch.arange(multimask_iou_scores.size(0), device=all_iou_scores.device)
        best_multimask_logits = multimask_logits[batch_indices, best_indices].unsqueeze(1)
        best_multimask_iou_scores = multimask_iou_scores[batch_indices, best_indices].unsqueeze(1)

        single_mask_logits = all_mask_logits[:, :1, :, :]
        single_mask_iou_scores = all_iou_scores[:, :1]
        stable = self._get_stability_scores(single_mask_logits)
        is_stable = stable >= self.dynamic_multimask_stability_thresh
        selected_masks = torch.where(
            is_stable[..., None, None].expand_as(single_mask_logits),
            single_mask_logits,
            best_multimask_logits,
        )
        selected_iou_scores = torch.where(
            is_stable.expand_as(single_mask_iou_scores),
            single_mask_iou_scores,
            best_multimask_iou_scores,
        )
        return selected_masks, selected_iou_scores


class StaticInteractiveSAM(nn.Module):
    """Checkpoint-rooted composition for static point/box/mask interaction.

    The model expects a cached final visual grid of shape
    [image batch, 256, embedding height, embedding width]. Point coordinates
    and boxes use absolute (x, y) pixel units in the padded native model image;
    boxes are ordered (x0, y0, x1, y1). Prior masks may be at any resolution
    and are reduced to the 4x prompt-mask grid internally.
    """

    def __init__(
        self,
        config: StaticInteractiveSAMConfig = DEFAULT_STATIC_INTERACTIVE_SAM_CONFIG,
    ) -> None:
        """Build the two checkpoint-visible tracker roots without a video/session wrapper."""
        super().__init__()
        self.config = config
        self.sam_prompt_encoder = PromptEncoder(
            embed_dim=256,
            image_embedding_size=config.image_embedding_size,
            input_image_size=config.input_image_size,
            mask_in_chans=16,
        )
        self.sam_mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=256,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            use_high_res_features=True,
            iou_prediction_use_sigmoid=not config.multiplex,
            pred_obj_scores=True,
            pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True,
            dynamic_multimask_via_stability=not config.multiplex,
            dynamic_multimask_stability_delta=0.05,
            dynamic_multimask_stability_thresh=0.98,
        )

    def project_high_res_features(
        self,
        raw_features: HighResolutionFeatures,
    ) -> HighResolutionFeatures:
        """Project cached 256-channel stride-4/2 features once for repeated prompt calls."""
        feature_s0, feature_s1 = raw_features
        embedding_height, embedding_width = self.config.image_embedding_size
        expected_s0 = (256, 4 * embedding_height, 4 * embedding_width)
        expected_s1 = (256, 2 * embedding_height, 2 * embedding_width)
        self._validate_raw_high_res_feature(feature_s0, expected_s0, "raw_features[0]")
        self._validate_raw_high_res_feature(feature_s1, expected_s1, "raw_features[1]")
        if feature_s0.size(0) != feature_s1.size(0):
            raise ValueError("raw high-resolution feature batches must match")
        if feature_s0.device != feature_s1.device:
            raise ValueError("raw high-resolution feature devices must match")
        if self.sam_mask_decoder.conv_s0 is None or self.sam_mask_decoder.conv_s1 is None:
            raise RuntimeError("static SAM head was built without high-resolution projections")
        return (
            self.sam_mask_decoder.conv_s0(feature_s0),
            self.sam_mask_decoder.conv_s1(feature_s1),
        )

    def forward(
        self,
        image_embeddings: Tensor,
        *,
        points: PointPrompts | None = None,
        boxes: Tensor | None = None,
        previous_mask_logits: Tensor | None = None,
        high_res_features: HighResolutionFeatures,
        multimask_output: bool = False,
    ) -> InteractiveMaskOutput:
        """Apply one point/box/prior-mask update to a cached visual embedding.

        A single image embedding can be repeated for a batch of independent
        prompt sets. In that case, projected high-resolution features may
        either have batch size one or already have the prompt batch size.
        """
        self._validate_image_embeddings(image_embeddings)
        prompt_batch_size = self._validate_prompt_inputs(
            image_embeddings.device,
            points,
            boxes,
            previous_mask_logits,
        )
        image_batch_size = image_embeddings.size(0)
        if image_batch_size == prompt_batch_size:
            repeat_image = False
        elif image_batch_size == 1:
            repeat_image = True
        else:
            raise ValueError(
                "image embedding batch must equal prompt batch, or be one cached image to repeat"
            )

        mask_inputs = self._prepare_previous_mask_inputs(previous_mask_logits)
        prepared_high_res_features = self._prepare_high_res_features(
            high_res_features,
            image_batch_size=image_batch_size,
            prompt_batch_size=prompt_batch_size,
        )
        sparse_embeddings, dense_embeddings = self.sam_prompt_encoder.forward(
            points,
            boxes,
            mask_inputs,
        )
        masks, iou_predictions, mask_tokens, object_score_logits = self.sam_mask_decoder.forward(
            image_embeddings=image_embeddings,
            image_pe=self.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
            repeat_image=repeat_image,
            high_res_features=prepared_high_res_features,
        )
        return InteractiveMaskOutput(
            low_res_masks=masks,
            iou_predictions=iou_predictions,
            mask_tokens=mask_tokens,
            object_score_logits=object_score_logits,
        )

    def _validate_image_embeddings(self, image_embeddings: Tensor) -> None:
        """Validate the final cached visual grid before any prompt work starts."""
        embedding_height, embedding_width = self.config.image_embedding_size
        expected_shape = (256, embedding_height, embedding_width)
        if image_embeddings.ndim != 4 or tuple(image_embeddings.shape[1:]) != expected_shape:
            raise ValueError(
                "image_embeddings must have shape "
                f"[batch, {expected_shape[0]}, {expected_shape[1]}, {expected_shape[2]}]"
            )
        if image_embeddings.size(0) == 0:
            raise ValueError("image_embeddings batch must not be empty")
        if image_embeddings.device != self.sam_prompt_encoder._get_device():
            raise ValueError("image_embeddings must be on the same device as the static SAM head")
        if not image_embeddings.is_floating_point():
            raise ValueError("image_embeddings must use a floating-point dtype")

    @staticmethod
    def _validate_raw_high_res_feature(
        feature: Tensor,
        expected_channels_and_spatial: tuple[int, int, int],
        name: str,
    ) -> None:
        """Validate one unprojected 256-channel high-resolution visual map."""
        if feature.ndim != 4 or tuple(feature.shape[1:]) != expected_channels_and_spatial:
            channels, height, width = expected_channels_and_spatial
            raise ValueError(f"{name} must have shape [batch, {channels}, {height}, {width}]")
        if feature.size(0) == 0:
            raise ValueError(f"{name} batch must not be empty")
        if not feature.is_floating_point():
            raise ValueError(f"{name} must use a floating-point dtype")

    def _validate_prompt_inputs(
        self,
        device: torch.device,
        points: PointPrompts | None,
        boxes: Tensor | None,
        previous_mask_logits: Tensor | None,
    ) -> int:
        """Validate each optional prompt and return their common batch size."""
        batch_sizes: list[int] = []
        if points is not None:
            coordinates, labels = points
            if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
                raise ValueError("point coordinates must have shape [batch, point_count, 2]")
            if labels.shape != coordinates.shape[:2]:
                raise ValueError("point labels must have shape [batch, point_count]")
            if not coordinates.is_floating_point():
                raise ValueError("point coordinates must use a floating-point dtype")
            if coordinates.device != device or labels.device != device:
                raise ValueError("point prompts must be on the image embedding device")
            if not bool(torch.isfinite(coordinates).all()):
                raise ValueError("point coordinates must be finite")
            valid_labels = (labels >= -1) & (labels <= 3)
            if not bool(valid_labels.all()):
                raise ValueError("point labels must be in the native SAM range [-1, 3]")
            batch_sizes.append(coordinates.size(0))
        if boxes is not None:
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError("boxes must have shape [batch, 4] in xyxy pixel order")
            if not boxes.is_floating_point():
                raise ValueError("boxes must use a floating-point dtype")
            if boxes.device != device:
                raise ValueError("boxes must be on the image embedding device")
            if not bool(torch.isfinite(boxes).all()):
                raise ValueError("boxes must be finite")
            batch_sizes.append(boxes.size(0))
        if previous_mask_logits is not None:
            if previous_mask_logits.ndim != 4 or previous_mask_logits.shape[1] != 1:
                raise ValueError("previous_mask_logits must have shape [batch, 1, height, width]")
            if previous_mask_logits.device != device:
                raise ValueError("previous_mask_logits must be on the image embedding device")
            if not previous_mask_logits.is_floating_point():
                raise ValueError("previous_mask_logits must use a floating-point dtype")
            if not bool(torch.isfinite(previous_mask_logits).all()):
                raise ValueError("previous_mask_logits must be finite")
            batch_sizes.append(previous_mask_logits.size(0))
        if any(batch_size == 0 for batch_size in batch_sizes):
            raise ValueError("prompt batches must not be empty")
        if len(set(batch_sizes)) > 1:
            raise ValueError("points, boxes, and previous_mask_logits must share one batch size")
        return batch_sizes[0] if batch_sizes else 1

    def _prepare_previous_mask_inputs(self, previous_mask_logits: Tensor | None) -> Tensor | None:
        """Resize prior mask logits to the prompt encoder's learned mask-input grid."""
        if previous_mask_logits is None:
            return None
        if previous_mask_logits.shape[-2:] == self.sam_prompt_encoder.mask_input_size:
            return previous_mask_logits
        return functional.interpolate(
            previous_mask_logits.float(),
            size=self.sam_prompt_encoder.mask_input_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    def _prepare_high_res_features(
        self,
        features: HighResolutionFeatures,
        *,
        image_batch_size: int,
        prompt_batch_size: int,
    ) -> HighResolutionFeatures:
        """Validate projected features and repeat one cached image's maps when needed."""
        feature_s0, feature_s1 = features
        embedding_height, embedding_width = self.config.image_embedding_size
        expected_s0 = (32, 4 * embedding_height, 4 * embedding_width)
        expected_s1 = (64, 2 * embedding_height, 2 * embedding_width)
        self._validate_projected_high_res_feature(feature_s0, expected_s0, "high_res_features[0]")
        self._validate_projected_high_res_feature(feature_s1, expected_s1, "high_res_features[1]")
        if feature_s0.device != feature_s1.device:
            raise ValueError("projected high-resolution feature devices must match")
        if feature_s0.device != self.sam_prompt_encoder._get_device():
            raise ValueError("high_res_features must be on the static SAM head device")

        if feature_s0.size(0) == prompt_batch_size and feature_s1.size(0) == prompt_batch_size:
            return features
        if image_batch_size == 1 and feature_s0.size(0) == feature_s1.size(0) == 1:
            return (
                torch.repeat_interleave(feature_s0, prompt_batch_size, dim=0),
                torch.repeat_interleave(feature_s1, prompt_batch_size, dim=0),
            )
        raise ValueError(
            "projected high-resolution feature batch must equal prompt batch, "
            "or be one feature pair for one cached image"
        )

    @staticmethod
    def _validate_projected_high_res_feature(
        feature: Tensor,
        expected_channels_and_spatial: tuple[int, int, int],
        name: str,
    ) -> None:
        """Validate one projected high-resolution map consumed by the decoder."""
        if feature.ndim != 4 or tuple(feature.shape[1:]) != expected_channels_and_spatial:
            channels, height, width = expected_channels_and_spatial
            raise ValueError(f"{name} must have shape [batch, {channels}, {height}, {width}]")
        if feature.size(0) == 0:
            raise ValueError(f"{name} batch must not be empty")
        if not feature.is_floating_point():
            raise ValueError(f"{name} must use a floating-point dtype")


class StaticInteractiveImageSAM(StaticInteractiveSAM):
    """Static image-predictor extension with the native no-memory embedding.

    StaticInteractiveSAM deliberately mirrors the 148 prompt/mask decoder
    tensors. The official image-level predictor additionally adds
    tracker.no_mem_embed to the final 72 x 72 feature grid before every
    interactive decode. Keeping that one tracker tensor in this subclass makes
    the image path faithful without importing tracker/video-memory machinery.
    """

    def __init__(
        self,
        config: StaticInteractiveSAMConfig = DEFAULT_STATIC_INTERACTIVE_SAM_CONFIG,
    ) -> None:
        """Create the 149-tensor static image inference subset."""
        super().__init__(config)
        self.no_mem_embed = nn.Parameter(torch.zeros((1, 1, 256)))

    def add_no_memory_embedding(self, image_embeddings: Tensor) -> Tensor:
        """Inject the learned no-memory token into a cached final visual grid."""
        self._validate_image_embeddings(image_embeddings)
        return image_embeddings + self.no_mem_embed.reshape(1, 256, 1, 1)


def build_static_interactive_sam(
    *,
    multiplex: bool = False,
    image_embedding_size: tuple[
        int,
        int,
    ] = DEFAULT_STATIC_INTERACTIVE_SAM_CONFIG.image_embedding_size,
    input_image_size: tuple[
        int,
        int,
    ] = DEFAULT_STATIC_INTERACTIVE_SAM_CONFIG.input_image_size,
) -> StaticInteractiveSAM:
    """Create the native static interactive head without loading a checkpoint.

    Callers must exact-load the selected tracker subset before serving requests.
    The optional spatial arguments exist only for isolated CPU testing; a
    production image embedding uses the default 72 x 72 / 1008 x 1008 layout.
    """
    return StaticInteractiveSAM(
        StaticInteractiveSAMConfig(
            multiplex=multiplex,
            image_embedding_size=image_embedding_size,
            input_image_size=input_image_size,
        )
    )


def build_static_interactive_image_sam(
    *,
    multiplex: bool = False,
    image_embedding_size: tuple[
        int,
        int,
    ] = DEFAULT_STATIC_INTERACTIVE_SAM_CONFIG.image_embedding_size,
    input_image_size: tuple[
        int,
        int,
    ] = DEFAULT_STATIC_INTERACTIVE_SAM_CONFIG.input_image_size,
) -> StaticInteractiveImageSAM:
    """Create the native image interactive subset, including no_mem_embed.

    Its state dictionary is exactly the 148 prompt/mask decoder tracker keys
    plus the one no_mem_embed tensor used by the official static image
    predictor. It remains free of tracker memory, video, Hydra, and upstream
    runtime dependencies.
    """
    return StaticInteractiveImageSAM(
        StaticInteractiveSAMConfig(
            multiplex=multiplex,
            image_embedding_size=image_embedding_size,
            input_image_size=input_image_size,
        )
    )
