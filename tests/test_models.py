# tests/test_models.py
import pytest
import torch
import torch.nn as nn

from widit import WiDiT, Unet, PRESETS, load_model


def _rand_2d(n=2, c=1, h=16, w=12):
    """Sizes chosen divisible by patch_size=2 used in tests/presets."""
    x = torch.randn(n, c, h, w)
    cond = torch.randn_like(x)
    t = torch.randint(0, 1000, (n,), dtype=torch.long)
    return x, t, cond


def _rand_3d(n=2, c=1, d=8, h=8, w=6):
    """All dimensions divisible by 2 (default patch_size)."""
    x = torch.randn(n, c, d, h, w)
    cond = torch.randn_like(x)
    t = torch.randint(0, 1000, (n,), dtype=torch.long)
    return x, t, cond


# -------------------- Core WiDiT (2D) --------------------

@pytest.mark.parametrize("out_channels", [1, 2])
def test_widit_2d_forward_shapes_and_grad(out_channels):
    torch.manual_seed(0)
    x, t, cond = _rand_2d(n=2, c=3, h=16, w=12)  # grid = (8,6)

    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=3,
        hidden_size=128,
        depth=4,
        num_heads=4,
        window_size=8,     # grid 8x6 gets padded along width inside the block(s)
        mlp_ratio=2.0,
        out_channels=out_channels,
    )
    # NEW ORDER: (x, timestep, *, conditioned=...)
    y = model(x, t, conditioned=cond)

    assert y.shape == (2, out_channels, 16, 12)

    target = torch.randn_like(y)
    loss = torch.nn.functional.mse_loss(y, target)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_widit_2d_tuple_window_and_padding():
    torch.manual_seed(0)
    # Choose H,W s.t. token grid (H/p, W/p) is NOT a multiple of window -> triggers padding.
    x, t, cond = _rand_2d(n=1, c=2, h=18, w=14)  # p=2 -> grid 9x7
    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=2,
        hidden_size=96,
        depth=3,
        num_heads=3,
        window_size=(7, 4),  # non-uniform ws; grid 9x7 pads to 14x8 internally
        mlp_ratio=2.0,
        out_channels=4,
    )
    y = model(x, t, conditioned=cond)
    assert y.shape == (1, 4, 18, 14)  # out_channels = 4


def test_widit_2d_timestep_none():
    torch.manual_seed(0)
    x, t, cond = _rand_2d(n=1, c=2, h=16, w=12)
    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=2,
        hidden_size=96,
        depth=2,
        num_heads=4,
        window_size=8,
        mlp_ratio=2.0,
    )
    y = model(x, timestep=None, conditioned=cond)
    assert y.shape == (1, 2, 16, 12)
    (y.sum()).backward()  # ensure differentiable without timestep


# -------------------- Core WiDiT (3D) --------------------

@pytest.mark.parametrize("out_channels", [1, 2])
def test_widit_3d_forward_shapes_and_grad(out_channels):
    torch.manual_seed(0)
    x, t, cond = _rand_3d(n=2, c=1, d=8, h=8, w=6)  # p=2 -> grid 4x4x3

    model = WiDiT(
        spatial_dim=3,
        patch_size=2,
        in_channels=1,
        hidden_size=144,
        depth=3,
        num_heads=6,
        window_size=(4, 4, 4),  # pads W-grid 3 -> 4 internally
        mlp_ratio=2.0,
        out_channels=out_channels,
    )
    y = model(x, t, conditioned=cond)
    assert y.shape == (2, out_channels, 8, 8, 6)

    target = torch.randn_like(y)
    loss = torch.nn.functional.mse_loss(y, target)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_widit_3d_nonuniform_window_padding():
    torch.manual_seed(0)
    # Make dims divisible by patch_size=2 to avoid conv3d flooring.
    x, t, cond = _rand_3d(n=1, c=2, d=10, h=10, w=8)  # grid 5x5x4
    model = WiDiT(
        spatial_dim=3,
        patch_size=2,
        in_channels=2,
        hidden_size=160,
        depth=2,
        num_heads=5,
        window_size=(5, 3, 4),  # will pad each token-grid axis appropriately
        mlp_ratio=2.0,
        out_channels=4,
    )
    y = model(x, t, conditioned=cond)
    assert y.shape == (1, 4, 10, 10, 8)  # 2*in_channels, original spatial sizes


# -------------------- CUDA (optional) --------------------

def test_widit_cuda_if_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    x, t, cond = _rand_2d(n=2, c=1, h=16, w=16)
    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=1,
        hidden_size=64,
        depth=2,
        num_heads=4,
        window_size=8,
        mlp_ratio=2.0,
        learn_sigma=True,
    ).cuda()
    y = model(x.cuda(), t.cuda(), conditioned=cond.cuda())
    assert y.is_cuda
    assert y.shape == (2, 2, 16, 16)


# -------------------- Error handling --------------------

def test_widit_bad_spatial_dim_asserts():
    with pytest.raises(AssertionError):
        _ = WiDiT(spatial_dim=4)  # only 2 or 3 supported


def test_widit_mismatched_conditioned_shape_raises():
    x, t, cond = _rand_2d(n=1, c=1, h=8, w=8)
    cond = cond[:, :, :7, :8]  # wrong H
    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=1,
        hidden_size=64,
        depth=1,
        num_heads=2,
    )
    with pytest.raises(AssertionError):
        _ = model(x, t, conditioned=cond)  # NEW ORDER


# -------------------- Persistence --------------------

def test_widit_save_and_load_roundtrip(tmp_path):
    torch.manual_seed(123)
    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=1,
        hidden_size=32,
        depth=2,
        num_heads=4,
        window_size=4,
        mlp_ratio=3.0,
        learn_sigma=False,
        use_conditioning=False,
    )
    for param in model.parameters():
        param.data.copy_(torch.randn_like(param))  # give the weights non-trivial values

    save_path = tmp_path / "checkpoints" / "widit.pt"
    model.save(save_path)

    assert save_path.exists()
    loaded = WiDiT.load(save_path, map_location="cpu")

    assert loaded.config == model.config
    original_state = model.state_dict()
    loaded_state = loaded.state_dict()
    for key in original_state:
        torch.testing.assert_close(loaded_state[key], original_state[key])
    assert all(not p.is_cuda for p in loaded.parameters())


def test_unet_save_and_load_roundtrip(tmp_path):
    torch.manual_seed(123)
    model = Unet(spatial_dim=2, in_channels=1, filters=8, kernel_size=3, layers=2, use_conditioning=False)
    for param in model.parameters():
        param.data.copy_(torch.randn_like(param))  # give the weights non-trivial values

    save_path = tmp_path / "checkpoints" / "unet.pt"
    model.save(save_path)

    assert save_path.exists()
    loaded = Unet.load(save_path, map_location="cpu")

    assert loaded.config == model.config
    original_state = model.state_dict()
    loaded_state = loaded.state_dict()
    for key in original_state:
        torch.testing.assert_close(loaded_state[key], original_state[key])
    assert all(not p.is_cuda for p in loaded.parameters())


def test_load_model_widit_roundtrip(tmp_path):
    torch.manual_seed(123)
    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=1,
        hidden_size=32,
        depth=2,
        num_heads=4,
        window_size=4,
        mlp_ratio=3.0,
        use_conditioning=False,
    )
    for param in model.parameters():
        param.data.copy_(torch.randn_like(param))

    save_path = tmp_path / "checkpoints" / "widit-load-model.pt"
    model.save(save_path)

    loaded = load_model(save_path)
    assert isinstance(loaded, WiDiT)
    assert loaded.config == model.config
    for key in model.state_dict():
        torch.testing.assert_close(loaded.state_dict()[key], model.state_dict()[key])


def test_load_model_unet_roundtrip(tmp_path):
    torch.manual_seed(123)
    model = Unet(spatial_dim=2, in_channels=1, filters=8, kernel_size=3, layers=2, use_conditioning=False)
    for param in model.parameters():
        param.data.copy_(torch.randn_like(param))

    save_path = tmp_path / "checkpoints" / "unet-load-model.pt"
    model.save(save_path)

    loaded = load_model(save_path)
    assert isinstance(loaded, Unet)
    assert loaded.config == model.config
    for key in model.state_dict():
        torch.testing.assert_close(loaded.state_dict()[key], model.state_dict()[key])


def test_load_model_raises_when_all_classes_fail(tmp_path):
    bad_path = tmp_path / "not_a_checkpoint.txt"
    bad_path.write_text("not a checkpoint")

    with pytest.raises(RuntimeError, match="All model classes failed"):
        _ = load_model(bad_path)


# -------------------- PRESETS --------------------

def _small_input_for_preset(name: str):
    """Return (x, t, cond) sized to be compatible with default patch/window and produce grads."""
    is_3d = ("3D" in name) or (
        (name.startswith("WiDiT-") or name.startswith("Unet-"))
        and "2D" not in name
    )
    is_unet = "Unet" in name
    needs_large = ("-L" in name) or ("-XL" in name)

    # Unet has `layers` maxpool downsamples; ensure spatial dims >= 2^(layers+1)
    # for reflect padding to be valid at the deepest layers.
    if is_3d:
        if is_unet and needs_large:
            return _rand_3d(n=1, c=1, d=32, h=32, w=32)
        if is_unet:
            return _rand_3d(n=1, c=1, d=16, h=16, w=16)
        return _rand_3d(n=1, c=1, d=8, h=8, w=8)
    else:
        if is_unet and needs_large:
            return _rand_2d(n=1, c=1, h=32, w=32)
        if is_unet:
            return _rand_2d(n=1, c=1, h=16, w=16)
        return _rand_2d(n=1, c=1, h=16, w=12)


def test_presets_dict_has_expected_entries():
    expected = {
        "WiDiT-B", "WiDiT-M", "WiDiT-L", "WiDiT-XL",
        "WiDiT2D-B", "WiDiT2D-M", "WiDiT2D-L", "WiDiT2D-XL",
        "WiDiT3D-B", "WiDiT3D-M", "WiDiT3D-L", "WiDiT3D-XL",
        "Unet-B", "Unet-M", "Unet-L", "Unet-XL",
        "Unet2D-B", "Unet2D-M", "Unet2D-L", "Unet2D-XL",
        "Unet3D-B", "Unet3D-M", "Unet3D-L", "Unet3D-XL",
    }
    assert expected.issubset(set(PRESETS.keys())), f"Missing presets: {expected - set(PRESETS.keys())}"


@pytest.mark.parametrize("name", [
    "WiDiT-B", "WiDiT-M", "WiDiT-L", "WiDiT-XL",
    "WiDiT2D-B", "WiDiT2D-M", "WiDiT2D-L", "WiDiT2D-XL",
    "WiDiT3D-B", "WiDiT3D-M", "WiDiT3D-L", "WiDiT3D-XL",
    "Unet-B", "Unet-M", "Unet-L", "Unet-XL",
    "Unet2D-B", "Unet2D-M", "Unet2D-L", "Unet2D-XL",
    "Unet3D-B", "Unet3D-M", "Unet3D-L", "Unet3D-XL",
])
def test_every_preset_builds_and_runs(name):
    torch.manual_seed(0)
    ctor = PRESETS[name]
    model = ctor(in_channels=1, out_channels=1)  # keep defaults for each preset
    x, t, cond = _small_input_for_preset(name)
    y = model(x, t, conditioned=cond)  # NEW ORDER

    # Validate output shape
    if ("3D" in name) or (
        (name.startswith("WiDiT-") or name.startswith("Unet-"))
        and "2D" not in name
    ):
        n, c, d, h, w = x.shape
        assert y.shape == (n, c, d, h, w)
    else:
        n, c, h, w = x.shape
        assert y.shape == (n, c, h, w)

    target = torch.randn_like(y)
    loss = torch.nn.functional.mse_loss(y, target)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


# -------------------- Unet interpolation path --------------------

def test_unet_2d_interpolates_for_odd_sizes(monkeypatch):
    import widit.models as models

    calls = []
    orig = models.F.interpolate

    def _wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return orig(*args, **kwargs)

    monkeypatch.setattr(models.F, "interpolate", _wrapped)

    model = Unet(spatial_dim=2, in_channels=1, filters=8, kernel_size=3, layers=2, use_conditioning=False)
    x = torch.randn(1, 1, 9, 11)
    t = torch.randint(0, 1000, (1,), dtype=torch.long)

    y = model(x, t)
    assert y.shape == (1, 1, 9, 11)
    target_size = x.shape[2:]
    size_calls = [c for c in calls if c[1].get("size") is not None]
    assert len(size_calls) == 2
    assert any(c[1].get("size") == target_size for c in size_calls)


def test_unet_3d_interpolates_for_odd_sizes(monkeypatch):
    import widit.models as models

    calls = []
    orig = models.F.interpolate

    def _wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return orig(*args, **kwargs)

    monkeypatch.setattr(models.F, "interpolate", _wrapped)

    model = Unet(spatial_dim=3, in_channels=1, filters=4, kernel_size=3, layers=2, use_conditioning=False)
    x = torch.randn(1, 1, 9, 9, 11)
    t = torch.randint(0, 1000, (1,), dtype=torch.long)

    y = model(x, t)
    assert y.shape == (1, 1, 9, 9, 11)
    target_size = x.shape[2:]
    size_calls = [c for c in calls if c[1].get("size") is not None]
    assert len(size_calls) == 2
    assert any(c[1].get("size") == target_size for c in size_calls)


def test_unet_add_timestep_noop_when_none():
    model = Unet(spatial_dim=2, in_channels=1, filters=4, kernel_size=3, layers=2, use_conditioning=False)
    x = torch.randn(2, 4, 8, 8)
    proj = torch.nn.Linear(16, 4)

    out1 = model._add_timestep(x, None, proj)
    out2 = model._add_timestep(x, torch.randn(2, 16), None)

    assert out1 is x
    assert out2 is x


# -------- Optional conditioning OFF path --------

def test_widit_unconditioned_path_runs_and_shapes():
    x = torch.randn(2, 3, 16, 12)
    model = WiDiT(spatial_dim=2, in_channels=3, hidden_size=128, depth=2,
                  num_heads=4, patch_size=2, window_size=8, use_conditioning=False, learn_sigma=True)
    y = model(x, timestep=torch.randint(0, 1000, (2,)))
    assert y.shape == (2, 3, 16, 12)  # 2 * in_channels


def test_widit_unconditioned_rejects_conditioned_arg():
    x = torch.randn(1, 1, 8, 8)
    cond = torch.randn_like(x)
    model = WiDiT(spatial_dim=2, in_channels=1, hidden_size=64, depth=1,
                  num_heads=2, patch_size=2, window_size=4, use_conditioning=False)
    with pytest.raises(AssertionError):
        _ = model(x, timestep=None, conditioned=cond)


def test_widit_timestep_projection_used_when_embed_dim_differs():
    torch.manual_seed(0)
    x, t, cond = _rand_2d(n=1, c=2, h=16, w=12)
    model = WiDiT(
        spatial_dim=2,
        patch_size=2,
        in_channels=2,
        hidden_size=96,
        depth=2,
        num_heads=4,
        window_size=8,
        mlp_ratio=2.0,
        timestep_embed_dim=64,  # force projection
    )
    assert model.timestep_in_proj is not None
    y = model(x, t, conditioned=cond)
    assert y.shape == (1, 2, 16, 12)


def test_widit_conditioned_requires_conditioned_arg():
    x = torch.randn(1, 1, 8, 8)
    model = WiDiT(spatial_dim=2, in_channels=1, hidden_size=64, depth=1,
                  num_heads=2, patch_size=2, window_size=4, use_conditioning=True)
    with pytest.raises(AssertionError):
        _ = model(x, timestep=None)  # no conditioned passed


# -------------------- WiDiT flip_average --------------------

def _small_widit(spatial_dim, use_conditioning=True, out_channels=2, output_head="upsample", patch_size=2):
    return WiDiT(
        spatial_dim=spatial_dim,
        patch_size=patch_size,
        in_channels=1,
        hidden_size=32,
        depth=2,
        num_heads=2,
        window_size=4,
        mlp_ratio=2.0,
        out_channels=out_channels,
        use_conditioning=use_conditioning,
        output_head=output_head,
    )


def _set_per_position_bias(model):
    """Make the (linear) head output only a fixed offset for each position in a patch."""
    final = model.final.linear
    with torch.no_grad():
        final.weight.zero_()
        final.bias.copy_(torch.arange(final.bias.numel(), dtype=final.bias.dtype))
    return final.bias.view(-1, model.out_channels)  # (p^k, out_channels)


@pytest.mark.parametrize("spatial_dim", [2, 3])
@pytest.mark.parametrize("mode", [True, "all"])
def test_widit_flip_average_cancels_per_position_offsets(spatial_dim, mode):
    torch.manual_seed(0)
    model = _small_widit(spatial_dim, output_head="linear").eval()
    offsets = _set_per_position_bias(model)
    x, t, cond = _rand_2d(h=8, w=8) if spatial_dim == 2 else _rand_3d(d=8, h=8, w=8)

    with torch.no_grad():
        plain = model(x, t, conditioned=cond)
        averaged = model(x, t, conditioned=cond, flip_average=mode)

    # Without averaging, the output varies with the position inside each patch.
    assert plain.flatten(2).std(dim=-1).min() > 0
    # With averaging over every flip, each channel is the mean of its offsets everywhere.
    expected = offsets.mean(dim=0).view(1, -1, *([1] * spatial_dim)).expand_as(averaged)
    assert torch.allclose(averaged, expected, atol=1e-5)


def test_widit_flip_average_false_is_unchanged():
    torch.manual_seed(0)
    model = _small_widit(2).eval()
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        assert torch.equal(model(x, t, conditioned=cond), model(x, t, conditioned=cond, flip_average=False))
        assert torch.equal(model(x, t, conditioned=cond), model._forward(x, t, cond))


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_flip_average_keeps_flip_equivariant_output(spatial_dim, monkeypatch):
    """An output that already flips with its inputs is unchanged by the averaging,
    and the conditioning image is flipped together with the input."""
    model = _small_widit(spatial_dim)
    monkeypatch.setattr(model, "_forward", lambda x, t, cond: 2 * x + cond)
    x, t, cond = _rand_2d(h=8, w=6) if spatial_dim == 2 else _rand_3d(d=4, h=6, w=8)
    for mode in (True, "all", "random"):
        assert torch.allclose(model(x, t, conditioned=cond, flip_average=mode), 2 * x + cond)


def test_widit_flip_average_unconditioned():
    torch.manual_seed(0)
    model = _small_widit(2, use_conditioning=False, output_head="linear").eval()
    offsets = _set_per_position_bias(model)
    x, t, _ = _rand_2d(h=8, w=8)
    with torch.no_grad():
        averaged = model(x, t, flip_average=True)
    assert torch.allclose(averaged, offsets.mean(dim=0).view(1, -1, 1, 1).expand_as(averaged), atol=1e-5)


def test_widit_flip_average_random_uses_one_flip_per_call(monkeypatch):
    torch.manual_seed(0)
    model = _small_widit(2, output_head="linear").eval()
    _set_per_position_bias(model)
    x, t, cond = _rand_2d(h=8, w=8)

    calls = []
    original = model._forward
    monkeypatch.setattr(model, "_forward", lambda *args: calls.append(1) or original(*args))

    with torch.no_grad():
        candidates = [
            model._forward(x.flip(axes), t, cond.flip(axes)).flip(axes) if axes else model._forward(x, t, cond)
            for axes in [(), (2,), (3,), (2, 3)]
        ]
        calls.clear()
        seen = set()
        for seed in range(20):
            torch.manual_seed(seed)
            out = model(x, t, conditioned=cond, flip_average="random")
            matches = [i for i, c in enumerate(candidates) if torch.allclose(out, c, atol=1e-6)]
            assert len(matches) >= 1
            seen.add(matches[0])
    assert len(calls) == 20  # one forward pass per call
    assert seen == {0, 1, 2, 3}  # every flip combination occurs, including no flip

    # Reproducible under a fixed seed.
    with torch.no_grad():
        torch.manual_seed(123)
        a = model(x, t, conditioned=cond, flip_average="random")
        torch.manual_seed(123)
        b = model(x, t, conditioned=cond, flip_average="random")
    assert torch.equal(a, b)


@pytest.mark.parametrize("bad", ["none", "ALL", 1, 2.0, None])
def test_widit_flip_average_rejects_unknown_values(bad):
    model = _small_widit(2)
    x, t, cond = _rand_2d(h=8, w=8)
    with pytest.raises(ValueError, match="flip_average"):
        model(x, t, conditioned=cond, flip_average=bad)


# ---- Output head: convolutional (default) and linear (legacy) ----

def _legacy_state_and_config(spatial_dim=2):
    """A checkpoint as saved before the output_head option existed (linear head, no key in config)."""
    torch.manual_seed(0)
    legacy = _small_widit(spatial_dim, output_head="linear")
    with torch.no_grad():
        for parameter in legacy.parameters():
            parameter.normal_(0, 0.05)
    config = dict(legacy.config)
    config.pop("output_head")
    config.pop("head_channels")
    return legacy, config


def _randomise(model, std=0.05):
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, std)
    return model


def _inputs(spatial_dim, size=8):
    return _rand_2d(h=size, w=size) if spatial_dim == 2 else _rand_3d(d=size, h=size, w=size)


@pytest.mark.parametrize("spatial_dim", [2, 3])
@pytest.mark.parametrize("use_conditioning", [True, False])
def test_widit_skip_head_is_default_and_shapes(spatial_dim, use_conditioning):
    model = WiDiT(spatial_dim=spatial_dim, hidden_size=32, depth=2, num_heads=2, window_size=4, out_channels=2,
                  use_conditioning=use_conditioning)
    assert model.output_head == "skip"
    assert model.config["output_head"] == "skip"
    assert model.config["head_channels"] == 32
    # One set of features per token, plus the full-resolution input (and conditioning image).
    assert model.final.linear.out_features == 32
    assert model.skip_channels == (2 if use_conditioning else 1)
    assert model.output_conv[0].in_channels == 32 + model.skip_channels
    assert model.output_conv[-1].out_channels == 2
    x, t, cond = _rand_2d(h=8, w=12) if spatial_dim == 2 else _rand_3d(d=4, h=8, w=12)
    kwargs = {"conditioned": cond} if use_conditioning else {}
    out = _randomise(model)(x, t, **kwargs)
    assert out.shape == (x.shape[0], 2, *x.shape[2:])


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_upsample_head_shapes(spatial_dim):
    model = WiDiT(spatial_dim=spatial_dim, hidden_size=32, depth=2, num_heads=2, window_size=4, out_channels=2,
                  output_head="upsample")
    assert model.output_head == "upsample"
    assert model.config["head_channels"] == 32
    # One set of features per token: no weight depends on the position within a patch.
    assert model.final.linear.out_features == 32
    convs = [m for m in model.output_conv if isinstance(m, (nn.Conv2d, nn.Conv3d))]
    assert len(convs) == 2
    assert convs[-1].out_channels == 2
    x, t, cond = _rand_2d(h=8, w=12) if spatial_dim == 2 else _rand_3d(d=4, h=8, w=12)
    out = _randomise(model)(x, t, conditioned=cond)
    assert out.shape == (x.shape[0], 2, *x.shape[2:])


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_conv_head_shapes(spatial_dim):
    model = _small_widit(spatial_dim, output_head="conv")
    assert model.final.linear.out_features == 2 ** spatial_dim * 32
    x, t, cond = _rand_2d(h=8, w=12) if spatial_dim == 2 else _rand_3d(d=4, h=8, w=12)
    assert model(x, t, conditioned=cond).shape == (x.shape[0], 2, *x.shape[2:])


def test_widit_linear_head_has_no_convolutions():
    model = _small_widit(2, output_head="linear")
    assert model.output_conv is None
    assert model.final.linear.out_features == 4 * 2
    assert not any(key.startswith("output_conv.") for key in model.state_dict())


def test_widit_rejects_unknown_output_head():
    with pytest.raises(ValueError, match="output_head"):
        _small_widit(2, output_head="deconv")


@pytest.mark.parametrize("output_head", ["skip", "upsample", "conv"])
def test_widit_convolutional_heads_start_at_zero_and_train(output_head):
    """adaLN-Zero: the output starts at zero, but gradients still reach the final layer (and, for
    the skip head, the zero-initialised weights from the input)."""
    torch.manual_seed(0)
    model = _small_widit(2, output_head=output_head)
    x, t, cond = _rand_2d(h=8, w=8)
    out = model(x, t, conditioned=cond)
    assert torch.allclose(out, torch.zeros_like(out))
    (out - 1).pow(2).mean().backward()
    assert model.final.linear.weight.grad.abs().sum() > 0
    assert all(conv.bias.abs().sum() == 0 for conv in model.output_conv if isinstance(conv, nn.Conv2d))
    if output_head == "skip":
        first = model.output_conv[0]
        assert first.weight[:, model.head_channels:].abs().sum() == 0
        assert first.weight.grad[:, model.head_channels:].abs().sum() > 0


def test_widit_reinitialising_skip_head_zeroes_input_weights():
    model = _randomise(_small_widit(2, output_head="skip"))
    model.init_weights()
    assert model.output_conv[0].weight[:, model.head_channels:].abs().sum() == 0


def _alternating(volume, spatial_dim):
    """Mean of the interior multiplied by (-1)^(i+j[+k]): the amplitude of the period-2
    checkerboard (zero for a field that is the same at every position of the patch grid)."""
    interior = volume[(..., *[slice(4, -4)] * spatial_dim)]
    grids = torch.meshgrid(*[torch.arange(n) for n in interior.shape[-spatial_dim:]], indexing="ij")
    sign = (-1.0) ** sum(grids)
    return (interior * sign).mean().abs().item()


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_upsample_head_cannot_make_patch_grid_pattern(spatial_dim):
    """The checkerboard comes from features that differ between positions within a patch while
    being the same in every patch. The upsample head's final layer has no per-position
    parameters, so the most it can give is the same features for every token, and linear
    interpolation and convolution turn those into a uniform field: there is no checkerboard
    whatever the weights."""
    model = _randomise(_small_widit(spatial_dim)).eval()
    with torch.no_grad():
        model.final.linear.weight.zero_()
        model.final.linear.bias.normal_()  # the same features for every token
        x, t, cond = _inputs(spatial_dim, 16)
        out = model(x, t, conditioned=cond)
    interior = out[(..., *[slice(2, -2)] * spatial_dim)]  # zero padding reaches 2 pixels in
    flat = interior.flatten(2)
    assert torch.allclose(flat, flat[..., :1].expand_as(flat), atol=1e-5)


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_conv_head_passes_per_position_offsets_as_checkerboard(spatial_dim):
    """Why the conv head was replaced: its final layer has its own bias for each position within
    a patch, and the two 3x3 convolutions only blur the resulting pattern."""
    model = _randomise(_small_widit(spatial_dim, output_head="conv")).eval()
    upsample = _randomise(_small_widit(spatial_dim)).eval()
    with torch.no_grad():
        for m in (model, upsample):
            m.final.linear.weight.zero_()
        offsets = torch.randn(2 ** spatial_dim, model.head_channels)
        offsets[0] += 1.0  # positions within a patch differ
        model.final.linear.bias.copy_(offsets.flatten())
        upsample.final.linear.bias.copy_(offsets.mean(dim=0))
        x, t, cond = _inputs(spatial_dim, 16)
        conv_pattern = _alternating(model(x, t, conditioned=cond), spatial_dim)
        upsample_pattern = _alternating(upsample(x, t, conditioned=cond), spatial_dim)
    assert conv_pattern > 1e-3
    assert upsample_pattern < 1e-6


def _period_two_power(image, spatial_dim):
    """Fraction of the interior's power at the period-2 frequencies (all axes alternating, or any one)."""
    interior = image[(..., *[slice(4, -4)] * spatial_dim)].double()
    interior = interior - interior.mean(dim=tuple(range(-spatial_dim, 0)), keepdim=True)
    spectrum = torch.fft.fftn(interior, dim=tuple(range(-spatial_dim, 0))).abs() ** 2
    sizes = interior.shape[-spatial_dim:]
    nyquist = [s // 2 for s in sizes]
    total = spectrum.sum()
    power = 0.0
    for mask in range(1, 2 ** spatial_dim):
        index = tuple(nyquist[a] if mask >> a & 1 else 0 for a in range(spatial_dim))
        power += spectrum[(..., *index)].sum()
    return (power / total).item()


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_skip_head_reproduces_period_two_detail_of_its_input(spatial_dim):
    """What the skip head is for: a diffusion model must predict the noise at every frequency,
    including the period-2 one. The skip head's convolutions see the full-resolution input, so
    even with no help from the transformer (final layer zero) the output can carry the input's
    period-2 detail. The upsample head without the transformer gives exactly nothing."""
    skip = _randomise(_small_widit(spatial_dim, output_head="skip")).eval()
    upsample = _randomise(_small_widit(spatial_dim, output_head="upsample")).eval()
    x, t, cond = _inputs(spatial_dim, 16)
    grids = torch.meshgrid(*[torch.arange(16)] * spatial_dim, indexing="ij")
    x = ((-1.0) ** sum(grids)).expand_as(x).contiguous()  # a pure period-2 pattern
    with torch.no_grad():
        for m in (skip, upsample):
            m.final.linear.weight.zero_()
            m.final.linear.bias.zero_()
            for conv in m.output_conv:
                if isinstance(conv, (nn.Conv2d, nn.Conv3d)):
                    conv.weight.normal_(0, 0.3)
                    conv.bias.zero_()
        skip_out = skip(x, t, conditioned=cond)
        upsample_out = upsample(x, t, conditioned=cond)
    assert torch.count_nonzero(upsample_out) == 0
    assert _period_two_power(skip_out, spatial_dim) > 0.05


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_skip_path_is_shift_equivariant_at_full_resolution(spatial_dim):
    """The path from the input through the skip connection knows nothing of the patch grid: shifting
    the input by one pixel (half a patch) shifts that part of the output by one pixel."""
    model = _randomise(_small_widit(spatial_dim, output_head="skip")).eval()
    x, t, cond = _inputs(spatial_dim, 16)
    with torch.no_grad():
        model.final.linear.weight.zero_()
        model.final.linear.bias.zero_()
        for conv in model.output_conv:
            if isinstance(conv, (nn.Conv2d, nn.Conv3d)):
                conv.weight.normal_(0, 0.3)
        axes = tuple(range(-spatial_dim, 0))
        shifts = (1,) * spatial_dim
        out = model(x, t, conditioned=cond)
        shifted = model(torch.roll(x, shifts, axes), t, conditioned=torch.roll(cond, shifts, axes))
    interior = (..., *[slice(4, -4)] * spatial_dim)
    torch.testing.assert_close(shifted[interior], torch.roll(out, shifts, axes)[interior])


def test_widit_upsample_head_interpolates_token_features():
    """The head before its convolutions is linear interpolation of the token grid."""
    model = _small_widit(2)
    tokens = torch.randn(1, 3 * 5, model.head_channels)
    up = model._upsample_tokens(tokens, (3, 5))
    assert up.shape == (1, model.head_channels, 6, 10)
    expected = torch.nn.functional.interpolate(
        tokens.transpose(1, 2).reshape(1, model.head_channels, 3, 5), scale_factor=2, mode="bilinear"
    )
    torch.testing.assert_close(up, expected)
    model3 = _small_widit(3)
    assert model3._upsample_tokens(torch.randn(2, 2 * 3 * 4, 32), (2, 3, 4)).shape == (2, 32, 4, 6, 8)


def test_widit_custom_head_channels():
    model = WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4, head_channels=8)
    assert model.final.linear.out_features == 8
    assert model.output_conv[0].in_channels == 8 + model.skip_channels
    upsample = WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4, head_channels=8, output_head="upsample")
    assert upsample.output_conv[0].in_channels == 8
    conv = WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4, head_channels=8, output_head="conv")
    assert conv.final.linear.out_features == 4 * 8
    with pytest.raises(AssertionError):
        WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4, head_channels=0)


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_legacy_checkpoint_loads_with_load(tmp_path, spatial_dim):
    """A checkpoint saved before output_head existed loads into the linear head and gives the
    same outputs as the model that saved it."""
    legacy, config = _legacy_state_and_config(spatial_dim)
    path = tmp_path / "legacy.pt"
    torch.save({"model_state": legacy.state_dict(), "config": config}, path)

    for loaded in (WiDiT.load(path), load_model(path)):
        assert isinstance(loaded, WiDiT)
        assert loaded.output_head == "linear"
        assert loaded.output_conv is None
        x, t, cond = _rand_2d(h=8, w=8) if spatial_dim == 2 else _rand_3d(d=4, h=8, w=8)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x, t, conditioned=cond), legacy(x, t, conditioned=cond))


def test_widit_legacy_state_dict_loads_into_default_model():
    """Loading an old state dict into a model built with the new default (e.g. by an app that
    constructs the model and then loads weights) switches the head back to linear."""
    legacy, _ = _legacy_state_and_config(2)
    model = _small_widit(2, output_head="skip")
    assert model.output_head == "skip"
    model.load_state_dict(legacy.state_dict())
    assert model.output_head == "linear"
    assert model.config["output_head"] == "linear"
    assert model.output_conv is None
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(model(x, t, conditioned=cond), legacy(x, t, conditioned=cond))


def test_widit_state_dict_load_inside_parent_module():
    """The head is matched even when the WiDiT is a submodule (as in a Lightning module)."""
    legacy, _ = _legacy_state_and_config(2)
    parent_old = nn.ModuleDict({"model": legacy})
    parent_new = nn.ModuleDict({"model": _small_widit(2)})
    parent_new.load_state_dict(parent_old.state_dict())
    assert parent_new["model"].output_head == "linear"


def _model(output_head, head_channels=8, patch_size=2, use_conditioning=True):
    return WiDiT(
        spatial_dim=2, patch_size=patch_size, hidden_size=32, depth=1, num_heads=2, window_size=4,
        out_channels=2, output_head=output_head, head_channels=head_channels, use_conditioning=use_conditioning,
    )


@pytest.mark.parametrize("saved_head", ["conv", "upsample", "skip"])
@pytest.mark.parametrize("target_head,target_channels", [
    ("linear", 8), ("conv", 16), ("upsample", 16), ("skip", 16), ("conv", 8), ("upsample", 8), ("skip", 8),
])
def test_widit_state_dict_switches_head(saved_head, target_head, target_channels):
    """A state dict saved with any head loads into a model built with any other head (or other
    head_channels), which is rebuilt to match and gives the saved model's outputs."""
    saved = _randomise(_model(saved_head, 8))
    target = _model(target_head, target_channels)
    target.load_state_dict(saved.state_dict())
    assert target.output_head == saved_head
    assert target.head_channels == 8
    assert target.config["head_channels"] == 8
    assert target.config["output_head"] == saved_head
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(target(x, t, conditioned=cond), saved(x, t, conditioned=cond))


@pytest.mark.parametrize("saved_head", ["skip", "upsample"])
@pytest.mark.parametrize("target_head", ["skip", "upsample", "conv", "linear"])
def test_widit_state_dict_switches_head_without_conditioning(saved_head, target_head):
    """Without conditioning the skip head takes one input channel; it is still told apart."""
    saved = _randomise(_model(saved_head, 8, use_conditioning=False))
    target = _model(target_head, 16, use_conditioning=False)
    target.load_state_dict(saved.state_dict())
    assert target.output_head == saved_head
    x, t, _ = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(target(x, t), saved(x, t))


@pytest.mark.parametrize("target_head", ["skip", "upsample", "conv", "linear"])
def test_widit_patch_size_one_skip_head_is_recognised(target_head):
    """With a patch size of 1 the skip head still differs from the others, by its input channels."""
    saved = _randomise(_model("skip", 8, patch_size=1))
    target = _model(target_head, 8, patch_size=1)
    target.load_state_dict(saved.state_dict())
    assert target.output_head == "skip"
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(target(x, t, conditioned=cond), saved(x, t, conditioned=cond))


@pytest.mark.parametrize("target_head,expected", [
    ("conv", "conv"), ("upsample", "upsample"), ("linear", "upsample"), ("skip", "upsample"),
])
def test_widit_patch_size_one_heads_are_interchangeable(target_head, expected):
    """With a patch size of 1 the conv and upsample heads have the same weights and outputs."""
    saved = _randomise(_model("upsample", 8, patch_size=1))
    target = _model(target_head, 8, patch_size=1)
    target.load_state_dict(saved.state_dict())
    assert target.output_head == expected
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(target(x, t, conditioned=cond), saved(x, t, conditioned=cond))


def test_widit_matching_state_dict_keeps_head_and_ignores_unrelated():
    model = _small_widit(2)
    head = model.final
    model.load_state_dict(_small_widit(2).state_dict())
    assert model.final is head  # same head kind and channels: not rebuilt
    # A state dict without the final layer (e.g. a partial, non-strict load) leaves the head alone.
    partial = {k: v for k, v in model.state_dict().items() if not k.startswith(("final.", "output_conv."))}
    model.load_state_dict(partial, strict=False)
    assert model.final is head
    linear = _small_widit(2, output_head="linear")
    linear_head = linear.final
    linear.load_state_dict(_small_widit(2, output_head="linear").state_dict())
    assert linear.final is linear_head


@pytest.mark.parametrize("output_head", ["skip", "upsample", "conv"])
def test_widit_save_and_load_roundtrip_convolutional_heads(tmp_path, output_head):
    model = _randomise(_small_widit(3, output_head=output_head))
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = WiDiT.load(path)
    assert loaded.config == model.config
    assert loaded.output_head == output_head
    x, t, cond = _rand_3d(d=4, h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, t, conditioned=cond), model(x, t, conditioned=cond))


@pytest.mark.parametrize("output_head", ["skip", "upsample", "conv"])
def test_widit_convolutional_heads_flip_average_runs(output_head):
    model = _small_widit(2, output_head=output_head).eval()
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        assert model(x, t, conditioned=cond, flip_average="all").shape == (x.shape[0], 2, 8, 8)


@pytest.mark.parametrize("output_head", ["linear", "conv", "upsample", "skip"])
def test_widit_freed_when_deleted(output_head):
    """A deleted model is freed at once, without waiting for the garbage collector.

    A reference cycle (such as a load_state_dict hook bound to the model) would keep large
    models and their gradients in memory between tests, and ran CI runners out of memory.
    """
    import gc
    import weakref

    gc.disable()
    try:
        model = _small_widit(2, output_head=output_head)
        model.load_state_dict(_small_widit(2, output_head="linear").state_dict())
        ref = weakref.ref(model)
        del model
        assert ref() is None
    finally:
        gc.enable()


# ---- Skip head: linear path and capacity ---------------------------------------------------------

def _skip(head_channels=8, head_layers=1, head_linear=True, spatial_dim=2, use_conditioning=True,
          head_modulation=True):
    return WiDiT(
        spatial_dim=spatial_dim, hidden_size=32, depth=1, num_heads=2, window_size=4, out_channels=2,
        output_head="skip", head_channels=head_channels, head_layers=head_layers, head_linear=head_linear,
        use_conditioning=use_conditioning, head_modulation=head_modulation,
    )


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_skip_head_has_linear_path_by_default(spatial_dim):
    model = _small_widit(spatial_dim, output_head="skip")
    assert model.head_linear and model.config["head_linear"] is True
    assert model.head_layers == 1 and model.config["head_layers"] == 1
    Conv = nn.Conv2d if spatial_dim == 2 else nn.Conv3d
    linear = model.output_linear
    assert isinstance(linear, Conv)
    assert linear.kernel_size == (1,) * spatial_dim  # acts on each pixel or voxel alone
    assert linear.in_channels == model.head_channels + model.skip_channels
    assert linear.out_channels == 2
    assert linear.weight.abs().sum() == 0 and linear.bias.abs().sum() == 0


@pytest.mark.parametrize("output_head", ["upsample", "conv", "linear"])
def test_widit_linear_path_only_in_skip_head(output_head):
    model = _small_widit(2, output_head=output_head)
    assert model.output_linear is None
    assert model.head_linear is False and model.config["head_linear"] is False
    assert not any(key.startswith("output_linear.") for key in model.state_dict())


def test_widit_skip_head_without_linear_path():
    model = _skip(head_linear=False)
    assert model.output_linear is None
    assert model.config["head_linear"] is False
    assert not any(key.startswith("output_linear.") for key in model.state_dict())


def test_widit_linear_path_starts_at_zero_and_trains():
    torch.manual_seed(0)
    model = _skip()
    x, t, cond = _rand_2d(h=8, w=8)
    out = model(x, t, conditioned=cond)
    assert torch.count_nonzero(out) == 0
    (out - x).pow(2).mean().backward()
    assert model.output_linear.weight.grad.abs().sum() > 0
    assert model.output_linear.bias.grad.abs().sum() > 0


def test_widit_reinitialising_skip_head_zeroes_linear_path():
    model = _randomise(_skip())
    model.init_weights()
    assert model.output_linear.weight.abs().sum() == 0
    assert model.output_linear.bias.abs().sum() == 0


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_linear_path_returns_input_exactly(spatial_dim):
    """What the linear path is for: at high noise a diffusion model must return (a multiple of) its
    input. With the linear path this is exact, through any trained state of the rest of the head;
    the path through the GELU alone can only approximate it."""
    model = _randomise(_small_widit(spatial_dim, output_head="skip")).eval()
    x, t, cond = _inputs(spatial_dim, 16)
    with torch.no_grad():
        model.final.linear.weight.zero_()
        model.final.linear.bias.zero_()
        last = model.output_conv[-1]
        last.weight.zero_()
        last.bias.zero_()
        model.output_linear.weight.zero_()
        model.output_linear.bias.zero_()
        model.output_linear.weight[0, model.head_channels] = 1.0  # output channel 0 <- input x
        model.head_adaln[-1].weight.zero_()  # no timestep modulation (identity)
        model.head_adaln[-1].bias.zero_()
        out = model(x, t, conditioned=cond)
    torch.testing.assert_close(out[:, 0], x[:, 0])
    assert torch.count_nonzero(out[:, 1]) == 0


@pytest.mark.parametrize("head_layers", [1, 2, 3])
@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_head_layers(spatial_dim, head_layers):
    model = WiDiT(spatial_dim=spatial_dim, hidden_size=32, depth=1, num_heads=2, window_size=4, out_channels=2,
                  head_channels=16, head_layers=head_layers)
    Conv = nn.Conv2d if spatial_dim == 2 else nn.Conv3d
    convs = [m for m in model.output_conv if isinstance(m, Conv)]
    gelus = [m for m in model.output_conv if isinstance(m, nn.GELU)]
    assert len(convs) == head_layers + 1
    assert len(gelus) == head_layers
    assert all(conv.out_channels == 16 for conv in convs[:-1])
    assert convs[-1].out_channels == 2
    assert all(conv.kernel_size == (3,) * spatial_dim for conv in convs)
    assert isinstance(model.output_conv[-1], Conv)
    x, t, cond = _inputs(spatial_dim, 8)
    out = _randomise(model)(x, t, conditioned=cond)
    assert out.shape == (x.shape[0], 2, *x.shape[2:])
    with pytest.raises(AssertionError):
        WiDiT(spatial_dim=spatial_dim, hidden_size=32, depth=1, num_heads=2, window_size=4, head_layers=0)


@pytest.mark.parametrize("head_layers", [1, 3])
def test_widit_deeper_head_still_starts_at_zero_and_is_shift_equivariant(head_layers):
    model = WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4, out_channels=2,
                  head_channels=16, head_layers=head_layers)
    x, t, cond = _inputs(2, 16)
    assert torch.count_nonzero(model(x, t, conditioned=cond)) == 0
    model = _randomise(model).eval()
    with torch.no_grad():
        model.final.linear.weight.zero_()
        model.final.linear.bias.zero_()
        out = model(x, t, conditioned=cond)
        shifted = model(torch.roll(x, (1, 1), (-2, -1)), t, conditioned=torch.roll(cond, (1, 1), (-2, -1)))
    interior = (..., slice(6, -6), slice(6, -6))
    torch.testing.assert_close(shifted[interior], torch.roll(out, (1, 1), (-2, -1))[interior])


@pytest.mark.parametrize("saved", [
    dict(head_channels=8, head_layers=1, head_linear=False),
    dict(head_channels=8, head_layers=1, head_linear=True),
    dict(head_channels=16, head_layers=3, head_linear=True),
    dict(head_channels=16, head_layers=2, head_linear=False),
])
@pytest.mark.parametrize("target", [
    dict(head_channels=8, head_layers=1, head_linear=True),
    dict(head_channels=32, head_layers=2, head_linear=False),
    dict(head_channels=16, head_layers=3, head_linear=True),
])
def test_widit_state_dict_matches_head_capacity_and_linear_path(saved, target):
    """A skip-head state dict loads into a model built with any other head_channels, head_layers or
    head_linear, which is rebuilt to match and gives the saved model's outputs."""
    saved_model = _randomise(_skip(**saved))
    model = _skip(**target)
    model.load_state_dict(saved_model.state_dict())
    for key, value in saved.items():
        assert getattr(model, key) == value
        assert model.config[key] == value
    assert (model.output_linear is not None) == saved["head_linear"]
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(model(x, t, conditioned=cond), saved_model(x, t, conditioned=cond))


@pytest.mark.parametrize("target_head", ["skip", "upsample", "conv", "linear"])
def test_widit_deep_upsample_head_state_dict_is_matched(target_head):
    saved = _randomise(WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4, out_channels=2,
                             output_head="upsample", head_channels=8, head_layers=2))
    model = _model(target_head, 16)
    model.load_state_dict(saved.state_dict())
    assert model.output_head == "upsample" and model.head_layers == 2 and model.output_linear is None
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(model(x, t, conditioned=cond), saved(x, t, conditioned=cond))


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_skip_checkpoint_from_before_linear_path_loads(tmp_path, spatial_dim):
    """Skip-head checkpoints saved before head_layers and head_linear existed (config without those
    keys, no output_linear weights) load without the linear path and give the same outputs."""
    old = _randomise(WiDiT(spatial_dim=spatial_dim, hidden_size=32, depth=1, num_heads=2, window_size=4,
                           out_channels=2, head_channels=8, head_linear=False))
    config = {k: v for k, v in old.config.items() if k not in ("head_layers", "head_linear")}
    path = tmp_path / "skip-v0.2.2.pt"
    torch.save({"model_state": old.state_dict(), "config": config}, path)
    for loaded in (WiDiT.load(path), load_model(path)):
        assert loaded.output_head == "skip"
        assert loaded.output_linear is None
        assert loaded.head_layers == 1 and loaded.config["head_linear"] is False
        x, t, cond = _inputs(spatial_dim, 8)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x, t, conditioned=cond), old(x, t, conditioned=cond))


@pytest.mark.parametrize("head_layers,head_linear", [(1, True), (3, True), (2, False)])
def test_widit_save_and_load_roundtrip_head_capacity(tmp_path, head_layers, head_linear):
    model = _randomise(_skip(head_channels=16, head_layers=head_layers, head_linear=head_linear))
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = WiDiT.load(path)
    assert loaded.config == model.config
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, t, conditioned=cond), model(x, t, conditioned=cond))


def test_widit_skip_head_linear_path_flip_average_and_no_conditioning():
    model = _skip(use_conditioning=False).eval()
    assert model.output_linear.in_channels == 8 + 1
    x, t, _ = _rand_2d(h=8, w=8)
    with torch.no_grad():
        assert model(x, t, flip_average="all").shape == (x.shape[0], 2, 8, 8)


# ---- Skip head: timestep modulation --------------------------------------------------------------

def test_widit_skip_head_modulation_by_default():
    model = _small_widit(2, output_head="skip")
    assert model.head_modulation and model.config["head_modulation"] is True
    conv_in = model.head_channels + model.skip_channels
    last = model.head_adaln[-1]
    assert last.out_features == 2 * (conv_in + model.head_layers * model.head_channels)
    assert last.weight.abs().sum() == 0 and last.bias.abs().sum() == 0


@pytest.mark.parametrize("output_head", ["upsample", "conv", "linear"])
def test_widit_modulation_only_in_skip_head(output_head):
    model = _small_widit(2, output_head=output_head)
    assert model.head_adaln is None
    assert model.config["head_modulation"] is False
    assert not any(key.startswith("head_adaln.") for key in model.state_dict())


@pytest.mark.parametrize("spatial_dim", [2, 3])
@pytest.mark.parametrize("head_layers", [1, 2])
def test_widit_modulation_starts_as_identity(spatial_dim, head_layers):
    """A new model with modulation gives the same output as the same weights without it."""
    torch.manual_seed(0)
    with_mod = _randomise(WiDiT(spatial_dim=spatial_dim, hidden_size=32, depth=1, num_heads=2, window_size=4,
                                out_channels=2, head_channels=8, head_layers=head_layers))
    with torch.no_grad():
        with_mod.head_adaln[-1].weight.zero_()
        with_mod.head_adaln[-1].bias.zero_()
    without = WiDiT(spatial_dim=spatial_dim, hidden_size=32, depth=1, num_heads=2, window_size=4,
                    out_channels=2, head_channels=8, head_layers=head_layers, head_modulation=False)
    state = {k: v for k, v in with_mod.state_dict().items() if not k.startswith("head_adaln.")}
    without.load_state_dict(state)
    x, t, cond = _inputs(spatial_dim, 8)
    with torch.no_grad():
        torch.testing.assert_close(with_mod(x, t, conditioned=cond), without(x, t, conditioned=cond))


def test_widit_modulation_trains_from_zero():
    torch.manual_seed(0)
    model = _randomise(_skip())
    with torch.no_grad():
        model.head_adaln[-1].weight.zero_()
        model.head_adaln[-1].bias.zero_()
    x, t, cond = _rand_2d(h=8, w=8)
    (model(x, t, conditioned=cond) - x).pow(2).mean().backward()
    assert model.head_adaln[-1].weight.grad.abs().sum() > 0


def test_widit_linear_path_depends_on_timestep_with_modulation():
    """What the modulation is for: the best linear map from x_t to the predicted noise changes
    with the timestep. With modulation the linear path's effective weight on x_t depends on t;
    without it, the same input gives the same output at every timestep."""
    def head_only(head_modulation):
        model = _randomise(_skip(head_modulation=head_modulation)).eval()
        with torch.no_grad():
            model.final.linear.weight.zero_()
            model.final.linear.bias.zero_()
            for conv in model.output_conv:
                if isinstance(conv, nn.Conv2d):
                    conv.weight.zero_()
                    conv.bias.zero_()
            model.output_linear.weight.zero_()
            model.output_linear.bias.zero_()
            model.output_linear.weight[0, model.head_channels] = 1.0
        return model
    x, _, cond = _rand_2d(n=1, h=8, w=8)
    low, high = torch.tensor([10]), torch.tensor([900])
    with torch.no_grad():
        plain = head_only(False)
        torch.testing.assert_close(plain(x, low, conditioned=cond), plain(x, high, conditioned=cond))
        modulated = head_only(True)
        out_low, out_high = modulated(x, low, conditioned=cond), modulated(x, high, conditioned=cond)
    assert not torch.allclose(out_low, out_high)
    # Global per-channel modulation: each output is still an affine function of x, pixel by pixel.
    ratio = (out_low[:, 0] - out_low[:, 0].mean()) / (x[:, 0] - x[:, 0].mean())
    torch.testing.assert_close(ratio, torch.full_like(ratio, ratio.flatten()[0].item()), rtol=1e-3, atol=1e-3)


def test_widit_modulation_without_timestep_is_identity():
    """Regression passes no timestep: the head then runs without modulation."""
    model = _randomise(WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4,
                             out_channels=1, use_conditioning=False, head_channels=8)).eval()
    plain = WiDiT(spatial_dim=2, hidden_size=32, depth=1, num_heads=2, window_size=4, out_channels=1,
                  use_conditioning=False, head_channels=8, head_modulation=False)
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("head_adaln.")})
    x = torch.randn(2, 1, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(model(x), plain(x))


@pytest.mark.parametrize("spatial_dim", [2, 3])
def test_widit_modulated_head_is_shift_equivariant(spatial_dim):
    model = _randomise(_small_widit(spatial_dim, output_head="skip")).eval()
    x, t, cond = _inputs(spatial_dim, 16)
    with torch.no_grad():
        model.final.linear.weight.zero_()
        model.final.linear.bias.zero_()
        axes = tuple(range(-spatial_dim, 0))
        shifts = (1,) * spatial_dim
        out = model(x, t, conditioned=cond)
        shifted = model(torch.roll(x, shifts, axes), t, conditioned=torch.roll(cond, shifts, axes))
    interior = (..., *[slice(4, -4)] * spatial_dim)
    torch.testing.assert_close(shifted[interior], torch.roll(out, shifts, axes)[interior])


@pytest.mark.parametrize("saved_mod,target_mod", [(False, True), (True, False), (True, True)])
def test_widit_state_dict_matches_head_modulation(saved_mod, target_mod):
    saved = _randomise(_skip(head_modulation=saved_mod))
    model = _skip(head_modulation=target_mod)
    model.load_state_dict(saved.state_dict())
    assert model.head_modulation == saved_mod and model.config["head_modulation"] == saved_mod
    assert (model.head_adaln is not None) == saved_mod
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(model(x, t, conditioned=cond), saved(x, t, conditioned=cond))


def test_widit_skip_checkpoint_from_before_modulation_loads(tmp_path):
    """Skip-head checkpoints with the linear path but saved before head_modulation existed load
    without modulation and give the same outputs."""
    old = _randomise(_skip(head_modulation=False))
    config = {k: v for k, v in old.config.items() if k != "head_modulation"}
    path = tmp_path / "skip-v0.2.3.pt"
    torch.save({"model_state": old.state_dict(), "config": config}, path)
    for loaded in (WiDiT.load(path), load_model(path)):
        assert loaded.head_adaln is None and loaded.head_linear and not loaded.head_modulation
        x, t, cond = _rand_2d(h=8, w=8)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x, t, conditioned=cond), old(x, t, conditioned=cond))


def test_widit_modulated_head_roundtrip_and_flip_average(tmp_path):
    model = _randomise(_skip(head_layers=2))
    path = tmp_path / "model.pt"
    model.save(path)
    loaded = WiDiT.load(path)
    assert loaded.config == model.config
    x, t, cond = _rand_2d(h=8, w=8)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, t, conditioned=cond), model(x, t, conditioned=cond))
        assert loaded(x, t, conditioned=cond, flip_average="all").shape == (x.shape[0], 2, 8, 8)
