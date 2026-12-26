import itertools
from typing import Sequence
from abc import ABC
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .patch import PatchEmbed
from .blocks import WiDiTBlock, WiDiTFinalLayer
from .timesteps import TimestepEmbedder
from .window import _to_sizes, _prod


class ModelBase(nn.Module, ABC):
    def save(self, path: str | Path) -> None:
        """Save model weights and configuration to a single file."""
        obj = {
            "model_state": self.state_dict(),
            "config": self.config,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(obj, path)

    @classmethod
    def load(cls, path: str, map_location="cpu"):
        """Load model and weights from file."""
        checkpoint = torch.load(path, map_location=map_location)
        config = dict(checkpoint["config"])
        if cls is WiDiT:
            # Checkpoints saved before the convolutional output head existed used the linear head.
            config.setdefault("output_head", "linear")
        model = cls(**config)
        model.load_state_dict(checkpoint["model_state"])
        return model


class WiDiT(ModelBase):
    """
    SwinIR-style DiT with N-D windowed attention (2D or 3D), no downsampling.

    If `use_conditioning=True`, the model expects an additional conditioning image/volume
    and uses two PatchEmbed streams concatenated along the token channel.
    If `use_conditioning=False`, only the main input stream is used.

    The output head maps the tokens back to the full-resolution grid:

    * ``output_head="skip"`` (default): the upsample head below, with the model's full-resolution
      input (the input image and, with conditioning, the conditioning image) concatenated to the
      upsampled features before the two convolutions. The convolutions can then read fine-scale
      content, such as the noise a diffusion model must predict at every frequency, directly
      from the input, as the last layers of a U-Net do through its skip connections, rather
      than reconstruct it from the token grid. Every path to the output is shift-invariant at
      full resolution or passes through the interpolated token grid, so the head still has no
      parameter tied to the position within a patch. The weights from the input channels start
      at zero, so the output still starts at zero.

      With ``head_linear=True`` (default) a 1x1 (1x1x1) convolution of the same inputs is added
      to the output of the convolutions, so the head has a purely linear path from its input to
      its output. A diffusion model at high noise levels must return almost exactly its input
      (the noise is then nearly all of x_t), which a path through the GELU between the two
      convolutions can only approximate; without the linear path this leaves an error floor at
      every frequency. The 1x1 convolution acts on each pixel or voxel alone, so it adds no
      pattern tied to the patch grid. It starts at zero.

      With ``head_modulation=True`` (default) the head is also conditioned on the timestep, like
      the final layer (adaLN): a per-channel scale and shift computed from the timestep embedding
      is applied to the head's input (the upsampled features, the input image and the
      conditioning image, so the linear path's weights effectively depend on the timestep) and
      to the output of each hidden convolution. The best mapping from the input to the output
      changes with the noise level (at high noise the noise to predict is almost the input; at
      low noise it is a small, rescaled residual), and a head that cannot tell the noise levels
      apart leaves an error floor at high noise. The scale and shift are global per channel, so
      they add no spatial pattern; they start at zero (identity), so a new model starts as one
      without modulation. Without a timestep (regression) there is nothing to modulate and the
      head is the same as without the option.

      ``head_layers`` sets the number of hidden 3x3 (3x3x3) convolutions, each of `head_channels`
      channels and followed by a GELU, before the convolution to the output (default 1, the
      original two convolutions). With `head_channels` it sets the capacity of the head.
    * ``output_head="upsample"``: the final layer predicts `head_channels` features
      per token, the same for every pixel or voxel of its patch. The token grid of features
      is upsampled to full resolution by linear interpolation (bilinear or trilinear) and
      passed through two 3x3 (3x3x3) convolutions to give the output. No weight depends on
      the position within a patch, so the head cannot produce a fixed pattern with the
      period of the patch grid: for a patch size of 2, linear interpolation has zero
      response at the period-2 frequency, and the convolutions are shift-invariant
      ("resize-convolution", Odena et al. 2016, "Deconvolution and checkerboard artifacts").
    * ``output_head="conv"``: the final layer predicts `head_channels` features for every
      pixel or voxel of the patch, which are rearranged onto the full-resolution grid and
      passed through the same two convolutions. Each position within a patch still has its
      own weights in the final layer, so the convolutions only blur a checkerboard, and in
      practice one appears.
    * ``output_head="linear"``: the original head, which maps each token linearly to the
      output values of its patch and rearranges them. Each position within a patch has its
      own weights, and nothing mixes values across patch boundaries afterwards, so any
      systematic difference between positions appears as a checkerboard.

    Checkpoints saved with any head load into that head automatically, whether through
    `WiDiT.load` or `load_state_dict`; checkpoints saved before the `output_head` option
    existed load into the linear head, and skip-head checkpoints saved before `head_linear`
    existed load without the linear path (and those saved before `head_modulation` existed
    without modulation). `head_channels`, `head_layers`, `head_linear` and `head_modulation`
    are also read from the weights.
    """

    def __init__(
        self,
        *,
        spatial_dim: int,
        patch_size: int | Sequence[int] = 2,
        in_channels: int = 1,
        out_channels: int|None = None,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        window_size: int | Sequence[int] = 4,
        mlp_ratio: float = 4.0,
        use_conditioning: bool = True,
        use_flash_attention: bool = True,
        timestep_embed_dim: int | None = None,
        output_head: str = "skip",
        head_channels: int = 32,
        head_layers: int = 1,
        head_linear: bool = True,
        head_modulation: bool = True,
        **kwargs,
    ):
        super().__init__()

        # Store config to be able to recreate model later
        resolved_timestep_embed_dim = timestep_embed_dim or hidden_size

        self.config = dict(
            spatial_dim=spatial_dim,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            out_channels=out_channels,
            use_conditioning=use_conditioning,
            use_flash_attention=use_flash_attention,
            timestep_embed_dim=resolved_timestep_embed_dim,
            output_head=output_head,
            head_channels=head_channels,
            head_layers=head_layers,
            head_linear=head_linear,
            head_modulation=head_modulation,
        )

        assert spatial_dim in (2, 3), f"spatial_dim must be 2 or 3, got {spatial_dim}"

        # Core hyperparameters
        self.spatial_dim = spatial_dim
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.use_conditioning = use_conditioning
        self.use_flash_attention = use_flash_attention

        # Normalize per-axis hyperparameters
        self.patch_size_per_axis = _to_sizes(patch_size, self.spatial_dim)
        self.window_size_per_axis = _to_sizes(window_size, self.spatial_dim)

        # Attention sanity check
        assert (hidden_size % num_heads) == 0, (
            f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
        )

        # Patch embedders (channels-first inputs)
        if self.use_conditioning:
            # split token dim evenly across the two streams
            assert (hidden_size % 2) == 0, "hidden_size must be even when use_conditioning=True"
            half_hidden = hidden_size // 2
            self.input_patch_embed = PatchEmbed(
                patch_size=self.patch_size_per_axis,
                in_chans=in_channels,
                embed_dim=half_hidden,
                bias=True,
                spatial_dim=self.spatial_dim,
            )
            self.conditioned_patch_embed = PatchEmbed(
                patch_size=self.patch_size_per_axis,
                in_chans=in_channels,
                embed_dim=half_hidden,
                bias=True,
                spatial_dim=self.spatial_dim,
            )
        else:
            # single stream uses full hidden_size
            self.input_patch_embed = PatchEmbed(
                patch_size=self.patch_size_per_axis,
                in_chans=in_channels,
                embed_dim=hidden_size,
                bias=True,
                spatial_dim=self.spatial_dim,
            )
            self.conditioned_patch_embed = None  # explicitly absent

        # Optional conditioning via timestep embedding → match token dim (hidden_size)
        self.timestep_embed_dim = resolved_timestep_embed_dim
        self.timestep_embedder = TimestepEmbedder(self.timestep_embed_dim)
        self.timestep_in_proj = None
        if self.timestep_embed_dim != hidden_size:
            self.timestep_in_proj = nn.Linear(self.timestep_embed_dim, hidden_size)

        # Transformer blocks (Swin shift pattern: 0, ws//2, 0, ws//2, ...)
        shift_none = (0,) * self.spatial_dim
        shift_half = tuple(w // 2 for w in self.window_size_per_axis)
        self.blocks = nn.ModuleList([
            WiDiTBlock(
                dim=hidden_size,
                num_heads=num_heads,
                window_size=self.window_size_per_axis,
                shift_size=(shift_none if (i % 2 == 0) else shift_half),
                mlp_ratio=mlp_ratio,
                spatial_dim=self.spatial_dim,
                use_flash_attention=self.use_flash_attention,
            )
            for i in range(depth)
        ])

        # Final projection head (equal patch per axis enforced in unpatchify)
        self.hidden_size = hidden_size
        self._build_head(output_head, head_channels, head_layers, head_linear, head_modulation)

        self.init_weights()

    @property
    def skip_channels(self) -> int:
        """Channels of the full-resolution input that the skip head concatenates to its features."""
        return self.in_channels * (2 if self.use_conditioning else 1)

    def _build_head(
        self,
        output_head: str,
        head_channels: int,
        head_layers: int = 1,
        head_linear: bool = True,
        head_modulation: bool = True,
    ) -> None:
        """Create the final layer, and for the convolutional heads the convolutions after it."""
        if output_head not in OUTPUT_HEADS:
            raise ValueError(f"output_head must be one of {OUTPUT_HEADS}, got {output_head!r}")
        if output_head != "linear":
            assert head_channels > 0, f"head_channels must be positive, got {head_channels}"
            assert head_layers >= 1, f"head_layers must be at least 1, got {head_layers}"

        self.output_head = output_head
        self.head_channels = head_channels
        self.head_layers = head_layers
        # The linear path is part of the skip head only.
        self.head_linear = bool(head_linear) and output_head == "skip"
        # So is the timestep modulation.
        self.head_modulation = bool(head_modulation) and output_head == "skip"
        self.config["output_head"] = output_head
        self.config["head_channels"] = head_channels
        self.config["head_layers"] = head_layers
        self.config["head_linear"] = self.head_linear
        self.config["head_modulation"] = self.head_modulation

        final_channels = self.out_channels if output_head == "linear" else head_channels
        self.final = WiDiTFinalLayer(
            hidden_size=self.hidden_size,
            # The upsample and skip heads predict one set of features per token, shared by its whole patch
            patch_size=1 if output_head in ("upsample", "skip") else self.patch_size_per_axis[0],
            out_channels=final_channels,
            spatial_dim=self.spatial_dim,
        )
        self.final.init_weights()

        self.output_conv = None
        self.output_linear = None
        self.head_adaln = None
        if output_head != "linear":
            Conv = get_conv(self.spatial_dim)
            conv_in = head_channels + (self.skip_channels if output_head == "skip" else 0)
            layers = [Conv(conv_in, head_channels, kernel_size=3, padding=1), nn.GELU()]
            for _ in range(head_layers - 1):
                layers += [Conv(head_channels, head_channels, kernel_size=3, padding=1), nn.GELU()]
            layers.append(Conv(head_channels, self.out_channels, kernel_size=3, padding=1))
            self.output_conv = nn.Sequential(*layers)
            if self.head_linear:
                self.output_linear = Conv(conv_in, self.out_channels, kernel_size=1)
            if self.head_modulation:
                # Scale and shift for the head's input and for each hidden convolution's output
                self.head_adaln = nn.Sequential(
                    nn.SiLU(), nn.Linear(self.hidden_size, 2 * (conv_in + head_layers * head_channels), bias=True)
                )
            self._init_output_conv()

    def _init_output_conv(self) -> None:
        """Default (Kaiming) weights and zero biases.

        The final layer is zero-initialised (adaLN-Zero), so the head's features, and hence the
        model's output, start at zero; the convolutions are not zeroed, so gradients still reach
        the final layer. Because every position within a patch starts with the same (zero)
        weights, the head also starts free of any checkerboard (as in ICNR initialisation).
        The skip head's weights from the input channels start at zero too, so its output also starts
        at zero; they still receive gradients, because the second convolution is not zeroed.
        """
        for module in self.output_conv:
            if isinstance(module, (nn.Conv2d, nn.Conv3d)):
                module.reset_parameters()
                nn.init.constant_(module.bias, 0)
        if self.output_head == "skip":
            with torch.no_grad():
                self.output_conv[0].weight[:, self.head_channels:].zero_()
        if self.output_linear is not None:
            # Starts at zero; its weights still receive gradients, because its input is not zero.
            nn.init.zeros_(self.output_linear.weight)
            nn.init.zeros_(self.output_linear.bias)
        if self.head_adaln is not None:
            # adaLN-Zero: the modulation starts as the identity; it still receives gradients.
            nn.init.zeros_(self.head_adaln[-1].weight)
            nn.init.zeros_(self.head_adaln[-1].bias)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        """Let checkpoints saved with a different output head load into this model.

        This overrides the nn.Module method rather than registering a load_state_dict pre-hook:
        a hook bound to this model would make a reference cycle, so a model would not be freed
        when deleted until the garbage collector next ran.
        """
        self._match_head_to_state_dict(state_dict, prefix)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _match_head_to_state_dict(self, state_dict, prefix: str) -> None:
        """Rebuild the output head to match a state dict saved with another kind of head."""
        weight = state_dict.get(prefix + "final.linear.weight")
        if weight is None:
            return
        patch_volume = self.patch_size_per_axis[0] ** self.spatial_dim
        conv_weight = state_dict.get(prefix + "output_conv.0.weight")
        head_layers, head_linear = self.head_layers, self.config.get("head_linear", True)
        head_modulation = self.config.get("head_modulation", True)
        if conv_weight is None:
            output_head, head_channels = "linear", self.head_channels
        else:
            # The final layer gives `head_channels` features once per token (upsample and skip heads)
            # or once per pixel or voxel of the patch (conv head). The first convolution takes those
            # features, plus the full-resolution input for the skip head.
            final_channels, conv_in = weight.shape[0], conv_weight.shape[1]
            if conv_in == final_channels + self.skip_channels:
                output_head, head_channels = "skip", final_channels
            else:
                head_channels = conv_in
                output_head = "upsample" if final_channels == head_channels else "conv"
                if patch_volume == 1:  # the upsample and conv heads are then identical
                    output_head = self.output_head if self.output_head in ("upsample", "conv") else "upsample"
            # Convolutions sit at even indices of output_conv, with a GELU after each but the last.
            n_convs = sum(
                1 for key in state_dict
                if key.startswith(prefix + "output_conv.") and key.endswith(".weight")
            )
            head_layers = n_convs - 1
            head_linear = (prefix + "output_linear.weight") in state_dict
            head_modulation = any(key.startswith(prefix + "head_adaln.") for key in state_dict)
        if output_head == self.output_head and (
            output_head == "linear"
            or (
                head_channels == self.head_channels
                and head_layers == self.head_layers
                and head_linear == self.head_linear
                and head_modulation == self.head_modulation
            )
        ):
            return
        reference = self.final.linear.weight
        self._build_head(output_head, head_channels, head_layers, head_linear, head_modulation)
        self.final.to(device=reference.device, dtype=reference.dtype)
        if self.output_conv is not None:
            self.output_conv.to(device=reference.device, dtype=reference.dtype)
        if self.output_linear is not None:
            self.output_linear.to(device=reference.device, dtype=reference.dtype)
        if self.head_adaln is not None:
            self.head_adaln.to(device=reference.device, dtype=reference.dtype)

    def init_weights(self) -> None:
        def _xavier_linear(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_xavier_linear)

        self.timestep_embedder.init_weights()
        self.input_patch_embed.init_weights()
        if self.conditioned_patch_embed is not None:
            self.conditioned_patch_embed.init_weights()
        for block in self.blocks:
            block.init_weights()
        self.final.init_weights()
        if self.output_conv is not None:
            self._init_output_conv()

    def _unpatchify(self, token_tensor: torch.Tensor, spatial_sizes: tuple[int, ...]) -> torch.Tensor:
        batch_size, num_tokens, last_dim = token_tensor.shape
        patch_sizes = self.patch_size_per_axis
        k = self.spatial_dim
        # The linear head gives the output channels; the conv head gives head_channels features.
        out_channels = self.out_channels if self.output_conv is None else self.head_channels

        assert all(p == patch_sizes[0] for p in patch_sizes), "unpatchify assumes equal patch along each axis"
        patch_scalar = patch_sizes[0]

        token_grid_sizes = tuple(Si // patch_scalar for Si in spatial_sizes)
        assert _prod(token_grid_sizes) == num_tokens, \
            f"Token count mismatch in unpatchify: prod{token_grid_sizes} != {num_tokens}"
        assert last_dim == (patch_scalar ** k) * out_channels, \
            f"Last dim should be p^k * out_channels, got {last_dim} vs {(patch_scalar ** k) * out_channels}"

        x = token_tensor.view(batch_size, *token_grid_sizes, *([patch_scalar] * k), out_channels)
        perm = [0, 1 + 2 * k]  # N, C_out
        for i in range(k):
            perm.extend([1 + i, 1 + k + i])
        x = x.permute(*perm).contiguous()

        output_shape = [batch_size, out_channels]
        for i in range(k):
            output_shape.append(token_grid_sizes[i] * patch_scalar)
        return x.view(*output_shape)

    def forward(
        self,
        input_tensor: torch.Tensor,
        timestep: torch.Tensor | None = None,
        *,
        conditioned: torch.Tensor | None = None,
        flip_average: bool | str = False,
        **_: dict,
    ) -> torch.Tensor:
        """
        Args:
          input_tensor: (N, C, *spatial)
          timestep:     (N,) or None — optional diffusion timestep (or other scalar schedule)
          conditioned:  optional (N, C, *spatial) — REQUIRED if `use_conditioning=True`,
                        must be omitted if `use_conditioning=False`.
          flip_average: inference option against the period-2 checkerboard that the
                        per-position output of the patch head can produce.
                        ``False`` (default): a single forward pass, as before.
                        ``True`` or ``"all"``: run on every combination of flips of the
                        spatial axes (2**spatial_dim passes), flip each output back and
                        average. Fixed per-position offsets cancel exactly.
                        ``"random"``: one random combination of flips per call (one pass).
                        Called once per diffusion step, offsets change sign at random
                        between steps and mostly cancel. Uses torch's random generator.
                        Not meant for training. The flips act on `input_tensor` and
                        `conditioned`; the timestep is unchanged.

        Returns:
          (N, out_channels, *spatial)
        """
        assert input_tensor.ndim == 2 + self.spatial_dim, \
            f"input_tensor has incorrect shape {tuple(input_tensor.shape)}"

        if self.use_conditioning:
            assert conditioned is not None, \
                "This model was constructed with use_conditioning=True, but `conditioned` was not provided."
            assert conditioned.shape == input_tensor.shape, \
                "`conditioned` must match `input_tensor` shape"
        else:
            assert conditioned is None, \
                "This model was constructed with use_conditioning=False; do not pass `conditioned`."

        if flip_average is False:
            return self._forward(input_tensor, timestep, conditioned)

        spatial_axes = tuple(range(2, 2 + self.spatial_dim))
        if flip_average is True or flip_average == "all":
            flip_sets = [
                tuple(axis for axis, use in zip(spatial_axes, mask) if use)
                for mask in itertools.product((False, True), repeat=self.spatial_dim)
            ]
        elif flip_average == "random":
            mask = torch.randint(0, 2, (self.spatial_dim,)).tolist()
            flip_sets = [tuple(axis for axis, use in zip(spatial_axes, mask) if use)]
        else:
            raise ValueError(f"flip_average must be False, True, 'all' or 'random', got {flip_average!r}")

        def flip(tensor: torch.Tensor | None, axes: tuple[int, ...]) -> torch.Tensor | None:
            if tensor is None or not axes:
                return tensor
            return tensor.flip(axes)

        output = None
        for axes in flip_sets:
            result = flip(self._forward(flip(input_tensor, axes), timestep, flip(conditioned, axes)), axes)
            output = result if output is None else output + result
        return output / len(flip_sets)

    def _forward(
        self,
        input_tensor: torch.Tensor,
        timestep: torch.Tensor | None,
        conditioned: torch.Tensor | None,
    ) -> torch.Tensor:
        """A single forward pass, after the inputs have been checked."""
        batch_size = input_tensor.shape[0]
        spatial_sizes = tuple(input_tensor.shape[2 + i] for i in range(self.spatial_dim))

        # Patch-embed and (optionally) concatenate
        tokens_input = self.input_patch_embed(input_tensor)  # (N, T, H or H/2)
        if self.use_conditioning:
            tokens_cond = self.conditioned_patch_embed(conditioned)        # (N, T, H/2)
            tokens = torch.cat([tokens_input, tokens_cond], dim=-1)        # (N, T, H)
        else:
            tokens = tokens_input                                          # (N, T, H)

        # Token grid (per axis, in tokens)
        patch_scalar = self.patch_size_per_axis[0]
        token_grid_sizes = tuple(Si // patch_scalar for Si in spatial_sizes)
        assert _prod(token_grid_sizes) == tokens.shape[1], \
            f"Token count mismatch: prod{token_grid_sizes} vs {tokens.shape[1]}"

        # Optional timestep conditioning
        timestep_embedding = None
        if timestep is not None:
            timestep_embedding = self.timestep_embedder(timestep)          # (N, embed_dim)
            assert timestep_embedding.shape == (batch_size, self.timestep_embed_dim), \
                f"timestep embedding shape {tuple(timestep_embedding.shape)} must be (N, hidden={self.timestep_embed_dim})"
            if self.timestep_in_proj is not None:
                timestep_embedding = self.timestep_in_proj(timestep_embedding)
            assert timestep_embedding.shape == (batch_size, tokens.shape[-1]), \
                f"timestep embedding shape {tuple(timestep_embedding.shape)} must be (N, hidden={tokens.shape[-1]})"

        # Transformer backbone
        for block in self.blocks:
            tokens = block(tokens, timestep_embedding, *token_grid_sizes)

        # Head & unpatchify
        out_tokens = self.final(tokens, timestep_embedding)                 # (N, T, p^k * channels)
        if self.output_head in ("upsample", "skip"):
            output = self._upsample_tokens(out_tokens, token_grid_sizes)    # (N, head_channels, *spatial)
        else:
            output = self._unpatchify(out_tokens, spatial_sizes)
        if self.output_head == "skip":
            # The full-resolution input, read directly by the convolutions
            skip = [input_tensor, conditioned] if self.use_conditioning else [input_tensor]
            output = torch.cat([output, *skip], dim=1)                      # (N, head_channels + skip, *spatial)
        if self.output_conv is not None:
            output = self._run_output_conv(output, timestep_embedding)      # mixes across patch boundaries
        return output

    def _run_output_conv(self, head_input: torch.Tensor, timestep_embedding: torch.Tensor | None) -> torch.Tensor:
        """The convolutions of the head (and its linear path), modulated by the timestep if enabled."""
        modulation = None
        if self.head_adaln is not None and timestep_embedding is not None:
            extra_dims = (1,) * self.spatial_dim
            params = self.head_adaln(timestep_embedding)                     # (N, 2 * channels)
            shifts, scales = params[:, : params.shape[1] // 2], params[:, params.shape[1] // 2 :]
            sizes = [head_input.shape[1]] + [self.head_channels] * self.head_layers
            modulation = [
                (shift.reshape(*shift.shape, *extra_dims), scale.reshape(*scale.shape, *extra_dims))
                for shift, scale in zip(shifts.split(sizes, dim=1), scales.split(sizes, dim=1))
            ]
            shift, scale = modulation[0]
            head_input = head_input * (1 + scale) + shift
        output = head_input
        hidden = 0
        for module in self.output_conv:
            output = module(output)
            if modulation is not None and isinstance(module, (nn.Conv2d, nn.Conv3d)) and hidden < self.head_layers:
                hidden += 1
                shift, scale = modulation[hidden]
                output = output * (1 + scale) + shift                       # before the GELU
        if self.output_linear is not None:
            output = output + self.output_linear(head_input)                # linear path (skip head)
        return output

    def _upsample_tokens(self, token_tensor: torch.Tensor, token_grid_sizes: tuple[int, ...]) -> torch.Tensor:
        """Arrange per-token features on the token grid and interpolate them to full resolution."""
        batch_size, _, channels = token_tensor.shape
        grid = token_tensor.transpose(1, 2).reshape(batch_size, channels, *token_grid_sizes)
        return F.interpolate(
            grid,
            scale_factor=self.patch_size_per_axis[0],
            mode="trilinear" if self.spatial_dim == 3 else "bilinear",
            align_corners=False,
        )

    pass


OUTPUT_HEADS = ("skip", "upsample", "conv", "linear")


def get_conv(spatial_dim: int):
    return nn.Conv3d if spatial_dim == 3 else nn.Conv2d


def get_maxpool(spatial_dim: int):
    return nn.MaxPool3d if spatial_dim == 3 else nn.MaxPool2d


def get_upsample_mode(spatial_dim: int):
    return "trilinear" if spatial_dim == 3 else "bilinear"


def conv(
    spatial_dim: int,
    in_channels: int,
    filters: int,
    kernel_size: int,
    padding: int,
    activation: nn.Module | None,
):
    Conv = get_conv(spatial_dim)

    layers = [
        Conv(
            in_channels=in_channels,
            out_channels=filters,
            kernel_size=kernel_size,
            padding=padding,
            padding_mode="reflect",
        )
    ]

    if activation is not None:
        layers.append(activation)

    return nn.Sequential(*layers)


def conv_block(
    spatial_dim: int,
    in_channels: int,
    filters: int,
    kernel_size: int,
    padding: int,
    activation: nn.Module,
):
    return nn.Sequential(
        conv(spatial_dim, in_channels, filters, kernel_size, padding, activation),
        conv(spatial_dim, filters, filters, kernel_size, padding, activation),
    )


def down_block(
    spatial_dim: int,
    in_channels: int,
    filters: int,
    kernel_size: int,
    padding: int,
    activation: nn.Module,
):
    MaxPool = get_maxpool(spatial_dim)

    return nn.Sequential(
        MaxPool(kernel_size=2, stride=2),
        conv_block(spatial_dim, in_channels, filters, kernel_size, padding, activation),
    )


def up_block(
    spatial_dim: int,
    in_channels: int,
    filters: int,
    kernel_size: int,
    padding: int,
    activation: nn.Module,
):
    mode = get_upsample_mode(spatial_dim)

    return nn.Sequential(
        conv_block(spatial_dim, in_channels, filters, kernel_size, padding, activation),
        nn.Upsample(scale_factor=2, mode=mode, align_corners=False),
    )


class Unet(ModelBase):
    def __init__(
        self,
        *,
        in_channels: int,
        filters: int,
        kernel_size: int | Sequence[int],
        layers: int,
        spatial_dim: int = 3,
        out_channels: int|None = None,
        use_conditioning: bool = True,
        timestep_embed_dim: int | None = None,
    ):
        super().__init__()

        # Store config to be able to recreate model later
        self.config = dict(
            in_channels=in_channels,
            filters=filters,
            kernel_size=kernel_size,
            layers=layers,
            spatial_dim=spatial_dim,
            out_channels=out_channels,
            use_conditioning=use_conditioning,
        )

        assert spatial_dim in (2, 3), "spatial_dim must be 2 or 3"
        assert layers > 0, "Layers must be positive"

        out_channels = out_channels or in_channels
        self.out_channels = out_channels
        self.in_channels = in_channels

        if use_conditioning:
            in_channels *= 2  # Concatenate conditioning channel
        self.use_conditioning = use_conditioning

        self.layers = layers
        self.spatial_dim = spatial_dim
        self.kernel_size_per_axis = _to_sizes(kernel_size, self.spatial_dim)
        padding = tuple(k // 2 for k in self.kernel_size_per_axis)
        act = nn.ReLU()

        # Initial conv
        self.inconv = conv_block(
            spatial_dim,
            in_channels,
            filters,
            self.kernel_size_per_axis,
            padding,
            act,
        )

        # Timestep embedding (shared size projected per block)
        self.timestep_embed_dim = timestep_embed_dim or (filters * 4)
        self.config["timestep_embed_dim"] = self.timestep_embed_dim
        self.timestep_embedder = TimestepEmbedder(self.timestep_embed_dim)

        self.in_time_proj = nn.Linear(self.timestep_embed_dim, filters)

        # Down path
        self.down_blocks = nn.ModuleList()
        self.down_time_projs = nn.ModuleList()
        for i in range(layers):
            in_f = filters * (2**i)
            out_f = in_f * 2
            self.down_blocks.append(
                down_block(
                    spatial_dim,
                    in_f,
                    out_f,
                    self.kernel_size_per_axis,
                    padding,
                    act,
                )
            )
            self.down_time_projs.append(nn.Linear(self.timestep_embed_dim, out_f))

        # Bottleneck upsample
        self.bottleneck = nn.Upsample(
            scale_factor=2,
            mode=get_upsample_mode(spatial_dim),
            align_corners=False,
        )
        self.bottleneck_time_proj = nn.Linear(
            self.timestep_embed_dim, filters * (2**layers)
        )

        # Up path
        self.up_blocks = nn.ModuleList()
        self.up_time_projs = nn.ModuleList()
        for i in range(layers, 1, -1):
            out_f = filters * (2 ** (i - 1))
            in_f = filters * (2**i) + out_f
            self.up_blocks.append(
                up_block(
                    spatial_dim,
                    in_f,
                    out_f,
                    self.kernel_size_per_axis,
                    padding,
                    act,
                )
            )
            self.up_time_projs.append(nn.Linear(self.timestep_embed_dim, out_f))

        # Output
        self.outconv = nn.Sequential(
            conv(
                spatial_dim,
                filters * 3,
                filters,
                self.kernel_size_per_axis,
                padding,
                act,
            ),
            conv(
                spatial_dim,
                filters,
                out_channels,
                kernel_size=1,
                padding=0,
                activation=None,
            ),
        )
        self.out_time_proj = nn.Linear(self.timestep_embed_dim, filters * 3)

        self.init_weights()

    def init_weights(self) -> None:
        def _xavier_linear(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_xavier_linear)
        self.timestep_embedder.init_weights()

    def _add_timestep(
        self,
        x: torch.Tensor,
        timestep_embedding: torch.Tensor | None,
        projection: nn.Linear | None,
    ) -> torch.Tensor:
        if timestep_embedding is None or projection is None:
            return x

        temb = projection(timestep_embedding)
        temb = temb.view(temb.shape[0], temb.shape[1], *([1] * (x.ndim - 2)))
        return x + temb

    def forward(
        self,
        input_tensor: torch.Tensor,
        timestep: torch.Tensor | None = None,
        *,
        conditioned: torch.Tensor | None = None,
        **_: dict,
    ) -> torch.Tensor:
        """
        Args:
          input_tensor: (N, C, *spatial)
          timestep:     (N,) or None — optional diffusion timestep (or other scalar schedule)
          conditioned:  optional (N, C, *spatial) — REQUIRED if `use_conditioning=True`,
                        must be omitted if `use_conditioning=False`.

        Returns:
          (N, out_channels, *spatial)
        """
        assert input_tensor.ndim == 2 + self.spatial_dim, \
            f"input_tensor has incorrect shape {tuple(input_tensor.shape)}"

        if self.use_conditioning:
            assert conditioned is not None, \
                "This model was constructed with use_conditioning=True, but `conditioned` was not provided."
            assert conditioned.shape == input_tensor.shape, \
                "`conditioned` must match `input_tensor` shape"
        else:
            assert conditioned is None, \
                "This model was constructed with use_conditioning=False; do not pass `conditioned`."

        skip_conn = []
        timestep_embedding = (
            self.timestep_embedder(timestep) if timestep is not None else None
        )
        if timestep_embedding is not None:
            assert timestep_embedding.shape == (input_tensor.shape[0], self.timestep_embed_dim), \
                f"timestep embedding shape {tuple(timestep_embedding.shape)} must be (N, hidden={self.timestep_embed_dim})"

        # Concatenate conditioning if provided
        x = input_tensor
        if conditioned is not None:
            x = torch.cat((x, conditioned), dim=1)

        x = self.inconv(x)
        x = self._add_timestep(x, timestep_embedding, self.in_time_proj)
        skip_conn.append(x)

        for i in range(self.layers - 1):
            x = self.down_blocks[i](x)
            x = self._add_timestep(x, timestep_embedding, self.down_time_projs[i])
            skip_conn.append(x)

        x = self.down_blocks[-1](x)
        x = self._add_timestep(x, timestep_embedding, self.down_time_projs[-1])

        x = self.bottleneck(x)
        x = self._add_timestep(x, timestep_embedding, self.bottleneck_time_proj)

        for i in range(self.layers - 1):
            skip = skip_conn.pop()
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[2:],
                    mode=get_upsample_mode(self.spatial_dim),
                    align_corners=False,
                )
            x = self.up_blocks[i](torch.cat((skip, x), dim=1))
            x = self._add_timestep(x, timestep_embedding, self.up_time_projs[i])

        skip = skip_conn.pop()
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x,
                size=skip.shape[2:],
                mode=get_upsample_mode(self.spatial_dim),
                align_corners=False,
            )
        x = torch.cat((skip, x), dim=1)
        x = self._add_timestep(x, timestep_embedding, self.out_time_proj)
        x = self.outconv(x)

        return x

    pass


# ---- WiDiT presets ----
def WiDiT2D_B(**kw):   return WiDiT(spatial_dim=2, depth=12, hidden_size=768,   patch_size=2, num_heads=12, **kw)
def WiDiT2D_M(**kw):   return WiDiT(spatial_dim=2, depth=12, hidden_size=1024,  patch_size=2, num_heads=16, **kw)
def WiDiT2D_L(**kw):   return WiDiT(spatial_dim=2, depth=24, hidden_size=1024,  patch_size=2, num_heads=16, **kw)
def WiDiT2D_XL(**kw):  return WiDiT(spatial_dim=2, depth=28, hidden_size=1152,  patch_size=2, num_heads=16, **kw)

def WiDiT3D_B(**kw):   return WiDiT(spatial_dim=3, depth=12, hidden_size=768,   patch_size=2, num_heads=12, **kw)
def WiDiT3D_M(**kw):   return WiDiT(spatial_dim=3, depth=12, hidden_size=1024,  patch_size=2, num_heads=16, **kw)
def WiDiT3D_L(**kw):   return WiDiT(spatial_dim=3, depth=24, hidden_size=1024,  patch_size=2, num_heads=16, **kw)
def WiDiT3D_XL(**kw):  return WiDiT(spatial_dim=3, depth=28, hidden_size=1152,  patch_size=2, num_heads=16, **kw)

# ---- Unet presets ----
def Unet2D_B(**kw):   return Unet(spatial_dim=2, layers=3, filters=64,  kernel_size=3, **kw)
def Unet2D_M(**kw):   return Unet(spatial_dim=2, layers=3, filters=128, kernel_size=3, **kw)
def Unet2D_L(**kw):   return Unet(spatial_dim=2, layers=4, filters=128, kernel_size=3, **kw)
def Unet2D_XL(**kw):  return Unet(spatial_dim=2, layers=4, filters=256, kernel_size=3, **kw)

def Unet3D_B(**kw):   return Unet(spatial_dim=3, layers=3, filters=64,  kernel_size=3, **kw)
def Unet3D_M(**kw):   return Unet(spatial_dim=3, layers=3, filters=128, kernel_size=3, **kw)
def Unet3D_L(**kw):   return Unet(spatial_dim=3, layers=4, filters=128, kernel_size=3, **kw)
def Unet3D_XL(**kw):  return Unet(spatial_dim=3, layers=4, filters=256, kernel_size=3, **kw)

PRESETS = {
    # 2D
    "WiDiT2D-B":  WiDiT2D_B,
    "WiDiT2D-M":  WiDiT2D_M,
    "WiDiT2D-L":  WiDiT2D_L,
    "WiDiT2D-XL": WiDiT2D_XL,
    "Unet2D-B":  Unet2D_B,
    "Unet2D-M":  Unet2D_M,
    "Unet2D-L":  Unet2D_L,
    "Unet2D-XL": Unet2D_XL,
    # 3D
    "WiDiT-B":   WiDiT3D_B,
    "WiDiT-M":   WiDiT3D_M,
    "WiDiT-L":   WiDiT3D_L,
    "WiDiT-XL":  WiDiT3D_XL,
    "WiDiT3D-B":  WiDiT3D_B,
    "WiDiT3D-M":  WiDiT3D_M,
    "WiDiT3D-L":  WiDiT3D_L,
    "WiDiT3D-XL": WiDiT3D_XL,
    "Unet-B":    Unet3D_B,
    "Unet-M":    Unet3D_M,
    "Unet-L":    Unet3D_L,
    "Unet-XL":   Unet3D_XL,
    "Unet3D-B":  Unet3D_B,
    "Unet3D-M":  Unet3D_M,
    "Unet3D-L":  Unet3D_L,
    "Unet3D-XL": Unet3D_XL,
}


def load_model(checkpoint:Path) -> ModelBase:
    """Convenience function to load a model from checkpoint, inferring the class from the config."""
    for model_class in (Unet, WiDiT):
        try:
            model = model_class.load(checkpoint)
            break
        except Exception:
            continue
    else:
        raise RuntimeError("All model classes failed")

    return model