============
Architecture
============

This package provides two architectures for 2D images and 3D volumes:
``WiDiT``, a windowed diffusion Transformer, and ``Unet``, a convolutional
U-Net. Both can be used for conditional diffusion or for regression. The
diagrams show the conditional diffusion setup, in which the noisy input
``x_t`` and the conditioning image ``y`` go in and the model predicts the
noise ``ε_θ``. For regression, construct the model with
``use_conditioning=False`` and call it without a timestep. It then takes a
single input and predicts the output image directly.

WiDiT
=====

WiDiT (Windowed Diffusion Transformer) combines shifted-window self-attention
with adaptive layer normalisation for timestep conditioning. The token grid
and embedding dimension stay constant through all Transformer blocks: there is
no patch merging or downsampling.

.. image:: ./static/img/widit-architecture.png
   :alt: WiDiT architecture diagram
   :align: center

Patch embedding
---------------

A convolution with kernel size and stride ``p`` splits the input into
non-overlapping patches and projects each patch to a token. With
``use_conditioning=True``, the noisy input and the conditioning image each
pass through their own patch embedding (``E_x`` and ``E_y``), producing
``d/2`` features per token, and the two are concatenated to give ``d``
features. ``y`` must have the same shape as ``x_t``, so a low-resolution image
is resampled to the high-resolution grid first. With
``use_conditioning=False``, one patch embedding produces all ``d`` features.

Transformer blocks
------------------

Each block applies windowed multi-head self-attention (WinAttn), with a
learned relative position bias, and then an MLP (Linear → GELU → Linear). Each
branch is pre-normalised, modulated, gated by ``g`` and added back through a
residual connection. Alternate blocks cyclically shift the windows by half a
window along each axis, so that information crosses window boundaries.

The timestep is encoded with a sinusoidal embedding and an MLP to give a
conditioning vector ``c``. In each block, SiLU and a zero-initialised linear
layer map ``c`` to a shift ``β``, a scale ``γ`` and a gate ``g`` for each of
the two branches. Layer normalisation has no learned affine parameters. When
no timestep is given, ``β`` and ``γ`` are zero and ``g`` is one, which gives
ordinary pre-norm residual blocks for regression.

Output
------

A final layer norm, modulated by the timestep, is followed by a linear
projection to ``p^k × C_out`` values per token, where ``k`` is the number of
spatial dimensions. These are rearranged back into an image or volume. The
output modulation and the final projection are zero-initialised, so the
network's initial prediction is zero.

Settings
--------

=========================  ==========================  ===========
Symbol                     Argument                    Default
=========================  ==========================  ===========
``d``                      ``hidden_size``             768
``N``                      ``depth``                   12
heads                      ``num_heads``               12
``p``                      ``patch_size``              2
``w`` (tokens per axis)    ``window_size``             4
MLP width (× ``d``)        ``mlp_ratio``               4.0
timestep embedding width   ``timestep_embed_dim``      ``d``
=========================  ==========================  ===========

The cyclic shift is ``⌊w/2⌋`` tokens per axis. ``spatial_dim`` (2 or 3) and
``in_channels`` are required. ``out_channels`` defaults to ``in_channels``.

Presets (parameter counts for one input channel):

========  =====  =====  =======  ==========
Preset    ``N``  ``d``  heads    Parameters
========  =====  =====  =======  ==========
``_B``    12     768    12       130M
``_M``    12     1024   16       230M
``_L``    24     1024   16       457M
``_XL``   28     1152   16       674M
========  =====  =====  =======  ==========

Each preset exists for both dimensions, for example ``WiDiT2D_B`` and
``WiDiT3D_B``. The 2D and 3D versions have almost the same number of
parameters.

Output head
-----------

The output head maps the tokens back to the full-resolution grid. It is set by
``output_head``:

``"skip"`` (default)
    The ``"upsample"`` head below, with the model's full-resolution input (the
    input image and, with conditioning, the conditioning image) concatenated to
    the upsampled features before the two convolutions. A diffusion model has to
    predict the noise at every frequency, including the highest, period-2 one.
    The other heads must reconstruct that from the token grid; through the skip,
    the convolutions read it directly from the input, as the last layers of a
    U-Net do through its skip connections. The weights from the input start at
    zero, so the output starts at zero as with the other heads.

``"upsample"``
    The final layer predicts ``head_channels`` features per token (32 by
    default). The grid of token features is upsampled to full resolution by
    linear interpolation (bilinear in 2D, trilinear in 3D) and passed through
    two 3×3 (3×3×3) convolutions. No weight depends on the position within a
    patch, so the head cannot produce a fixed pattern with the period of the
    patch grid ("resize-convolution", Odena et al., 2016). It still cannot
    predict period-2 content well, however: the nonlinearity between the
    convolutions turns the token grid's own frequency into a period-2 harmonic,
    and a trained diffusion model still shows a checkerboard.

``"conv"``
    The final layer predicts ``head_channels`` features for each pixel of the
    patch; these are rearranged onto the full-resolution grid and passed
    through the same two convolutions. The final layer still has separate
    weights for each position in the patch, so the convolutions only blur any
    checkerboard.

``"linear"``
    The original head: each token is mapped linearly to the output values of
    its patch.

Checkpoints load into the head they were saved with, through ``WiDiT.load``
or ``load_state_dict``. Checkpoints saved before ``output_head`` existed load
into the linear head.

Flip averaging
--------------

With the ``"linear"`` or ``"conv"`` head, the output layer predicts each patch
of ``p^k`` pixels with separate weights for each position in the patch. A
trained model can therefore add a small fixed offset to each position, which
shows up as a period-``p`` checkerboard, most visibly in diffusion sampling,
where the offset is added at every step.

At inference, ``flip_average`` cancels it without retraining or changing the
checkpoint:

.. code-block:: python

    # Exact: average over every combination of flips (2**spatial_dim passes).
    out = model(x_t, t, conditioned=y, flip_average=True)

    # Cheap: one random combination of flips per call (one pass).
    out = model(x_t, t, conditioned=y, flip_average="random")

The input and the conditioning image are flipped, the output is flipped back,
and the results are averaged. A flip maps the patch grid onto itself, so a
fixed per-position offset moves to the mirrored position and the average
cancels it, while structure that flips with the input is kept. For
diffusion, pass it at every sampling step (for example through the sampler's
``model_kwargs``) rather than averaging finished samples. ``"random"``
then flips differently at each step, so offsets mostly cancel instead of
accumulating. The default, ``False``, is a single pass as before. The option
is meant for inference, not training.

U-Net
=====

``Unet`` is a convolutional encoder–decoder with skip connections between
corresponding resolutions. Each convolution is followed by a ReLU and uses
reflection padding. The encoder halves the spatial size with max-pooling and
doubles the channel count at each stage. The decoder upsamples with bilinear
(2D) or trilinear (3D) interpolation and concatenates the encoder features at
the same resolution. In conditional diffusion, ``x_t`` and ``y`` are
concatenated along the channel dimension before the first convolution.

The timestep embedding is projected separately for each stage and added to
its features (purple :math:`e_t` badges in the diagram).

.. image:: ./static/img/unet-architecture.png
   :alt: U-Net architecture diagram
   :align: center

Settings
--------

=====================  ==========================  =================
Symbol                 Argument                    Default
=====================  ==========================  =================
``f``                  ``filters``                 required
``L`` (pooling steps)  ``layers``                  required
kernel size            ``kernel_size``             required
timestep embedding     ``timestep_embed_dim``      ``4f``
=====================  ==========================  =================

The diagram shows ``L = 3``. Each additional layer adds one pooling stage and
one decoder stage.

Presets (kernel size 3, parameter counts for one input channel):

========  =====  =====  ===============  ===============
Preset    ``L``  ``f``  Parameters (2D)  Parameters (3D)
========  =====  =====  ===============  ===============
``_B``    3      64     8.4M             24M
``_M``    3      128    34M              95M
``_L``    4      128    130M             381M
``_XL``   4      256    520M             1.5B
========  =====  =====  ===============  ===============
