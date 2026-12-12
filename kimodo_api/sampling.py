"""Batch-one FP32 Kimodo-SOMA-RP v1.2, with and without sparse full-body keys."""
import torch
import torch.nn.functional as F


def attention(mha, x):
    """Unmasked self-attention. Pack heads once and avoid safe-softmax mask checks."""
    if x.device.type != "npu":
        return mha(x, x, x, need_weights=False)[0]
    batch, length, width = x.shape
    heads, depth = mha.num_heads, mha.head_dim
    # Preserve upstream projection order. Flattening batch and time first changes
    # the CANN matrix tiling and the rounding of the trained projection.
    packed = F.linear(x.transpose(0, 1), mha.in_proj_weight, mha.in_proj_bias)
    q, k, v = (packed.view(length, batch, 3, heads, depth).permute(2, 1, 3, 0, 4)
               .contiguous().view(3, batch * heads, length, depth).unbind(0))
    # Match PyTorch's math SDPA rounding, including scaling *both* operands.
    scale = depth ** -0.25
    logits = torch.bmm(q * scale, (k * scale).transpose(1, 2))
    result = torch.bmm(logits.softmax(-1), v).view(batch, heads, length, depth)
    ordered = result.permute(2, 0, 1, 3).reshape(length * batch, width)
    return mha.out_proj(ordered).view(length, batch, width).transpose(0, 1)


def guidance(prediction):
    # Without constraints, the constraint and unconditional branches coincide.
    text, *constraint, uncond = prediction.split(1)
    out = torch.add(uncond, text - uncond, alpha=2.0)
    return torch.add(out, constraint[0] - uncond, alpha=2.0) if constraint else out


def local_root(rep, root):
    """All frames valid. Duplicate the last finite difference without building masks."""
    from kimodo.motion_rep.feature_utils import diff_angles

    raw = rep.global_root_stats.unnormalize(root)
    heading = torch.atan2(raw[..., 4], raw[..., 3])
    angular = diff_angles(heading, rep.fps)
    planar = (raw[:, 1:, :3:2] - raw[:, :-1, :3:2]) * rep.fps
    vel = torch.cat((angular[..., None], planar), dim=-1)
    extended = torch.cat((vel, vel[:, -1:]), dim=1)
    return rep.local_root_stats.normalize(torch.cat((extended, raw[..., 1:2]), dim=-1))


def exact_gelu(x):
    """The tested torch-npu F.gelu dispatch approximates tanh despite approximate='none'."""
    if x.device.type == "npu":
        import torch_npu
        return torch_npu.npu_gelu(x, approximate="none")
    return F.gelu(x, approximate="none")


class Stage:
    def __init__(self, block, token, mapped, batch):
        if (block.training or block.use_text_mask or not block.input_first_heading_angle
                or block.norm_first or block.num_text_tokens != 50):
            raise ValueError("Expected the evaluation-mode SOMA-RP v1.2 transformer")
        self.block = block
        self.batch = batch
        # Zero-padded slots still participate in attention after bias and PE.
        padded = token.new_zeros((batch, block.num_text_tokens, token.shape[-1]))
        padded[:1, :1] = token
        self.text = block.embed_text(padded)
        heading = token.new_tensor([[1.0, 0.0]] * batch)
        self.heading = block.linear_first_heading_angle(heading).unsqueeze(1)
        self.times = block.embed_timestep(mapped)
        self.prefix = block.num_text_tokens + 2

    def __call__(self, motion, i):
        block = self.block
        data = block.input_linear(motion)
        timestep = self.times[i:i + 1].expand(self.batch, -1, -1)
        x = block.sequence_pos_encoder(torch.cat((self.text, timestep, self.heading, data), dim=1))
        for layer in block.seqTransEncoder.layers:
            x = layer.norm1(x + attention(layer.self_attn, x))
            x = layer.norm2(x + layer.linear2(exact_gelu(layer.linear1(x))))
        return block.output_linear(x[:, self.prefix:])


class Sampler:
    """Prepare once per request; denoising steps retain a data dependency on motion."""
    def __init__(self, model, token, noise, steps, conditions=None):
        net = model.denoiser.model
        if (net.training or net.motion_mask_mode != "concat"
                or model.denoiser.cfg_type_default != "separated"
                or model.motion_rep.motion_rep_dim != 369):
            raise ValueError("This graph requires the unmodified SOMA-RP v1.2 model in eval mode")
        d = model.diffusion
        count = torch.tensor([steps], device=model.device)
        use, mapped = d.space_timesteps(count[0])
        d.calc_diffusion_vars(use)
        self.recip = d.sqrt_recip_alphas_cumprod[:, None, None, None]
        self.recipm1 = d.sqrt_recipm1_alphas_cumprod[:, None, None, None]
        prev = d.alphas_cumprod_prev[:, None, None, None]
        self.a = torch.sqrt(prev)
        self.b = torch.sqrt(1.0 - prev)
        self.rep = model.motion_rep
        self.batch = 3 if conditions is not None else 2
        self.root = Stage(net.root_model, token, mapped[:steps], self.batch)
        self.body = Stage(net.body_model, token, mapped[:steps], self.batch)
        self.mask = noise.new_zeros((self.batch, *noise.shape[1:]))
        self.observed = None
        if conditions is not None:
            observed, motion_mask = conditions
            # Separated CFG: only branch 1 carries constraints. Transfer just one mask.
            self.mask[1:2] = motion_mask.to(noise)
            self.observed = observed.to(noise)
            self.keep = self.mask.bool()

    def step(self, motion, i):
        shared = motion.expand(self.batch, -1, -1)
        if self.observed is not None:
            shared = torch.where(self.keep, self.observed, shared)
        root = self.root(torch.cat((shared, self.mask), dim=-1), i)
        local = local_root(self.rep, root)
        body_inputs = torch.cat((local, shared[..., self.rep.body_slice], self.mask), dim=-1)
        body = self.body(body_inputs, i)
        clean = guidance(torch.cat((root, body), dim=-1))
        eps = (self.recip[i] * motion - clean) / self.recipm1[i]
        return clean * self.a[i] + self.b[i] * eps


def sample(model, rep, token, request, constraints, report):
    generator = torch.Generator(device="cpu").manual_seed(request.seed)
    noise = torch.randn(
        (1, request.frames, rep.motion_rep_dim), device="cpu", dtype=torch.float32,
        generator=generator,
    ).to(model.device)
    conditioning = None
    if constraints:
        conditioning = rep.create_conditions_from_constraints_batched(
            constraints, torch.tensor([request.frames]), to_normalize=True, device="cpu"
        )
    sampler = Sampler(model, token.to(model.device), noise, request.steps, conditioning)
    motion = noise
    for i in reversed(range(request.steps)):
        report("denoising", request.steps - 1 - i)
        motion = sampler.step(motion, i)
    return motion.cpu()
