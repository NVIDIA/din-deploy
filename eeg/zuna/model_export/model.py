# SPDX-License-Identifier: Apache-2.0
"""Exportable ZUNA encoder and decoder built on the upstream modules."""

import torch
from apps.AY2latent_bci.transformer import DecoderTransformerArgs, EncoderDecoder
from torch import nn
from torch.nn import functional as F


def build_model(config):
    known = DecoderTransformerArgs.__dataclass_fields__
    args = DecoderTransformerArgs(**{key: value for key, value in config.items() if key in known})
    if args.rope_dim != 4 or args.ape_dim != 0 or args.encoder_latent_downsample_factor != 1:
        raise ValueError("Expected the ZUNA 1.1 layout: 4D RoPE, no APE, one register per token")
    return EncoderDecoder(args).eval()


def rotate(x, rotation):
    # x: B S H D, rotation: S D/2 2 2
    pairs = x.float().unflatten(-1, (-1, 2))
    rotation = rotation[None, :, None]
    first = pairs[..., 0] * rotation[..., 0, 0] + pairs[..., 1] * rotation[..., 0, 1]
    second = pairs[..., 0] * rotation[..., 1, 0] + pairs[..., 1] * rotation[..., 1, 1]
    return torch.stack((first, second), dim=-1).flatten(-2).type_as(x)


def attend(module, query, context, rotation):
    # One recording per call, so upstream's FlexAttention document mask is all ones and is dropped.
    query, context = query.to(module.wq.weight.dtype), context.to(module.wq.weight.dtype)
    q = module.q_norm(module.wq(query).unflatten(-1, (module.n_heads, module.head_dim)))
    k = module.k_norm(module.wk(context).unflatten(-1, (module.n_heads, module.head_dim)))
    v = module.wv(context).unflatten(-1, (module.n_heads, module.head_dim))
    q, k = rotate(q, rotation), rotate(k, rotation)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return module.wo(out.transpose(1, 2).flatten(2)).float()


def feed_forward(layer, x):
    return layer.ffn_norm_post(layer.feed_forward(x.to(layer.feed_forward.w1.weight.dtype)).float())


class Encoder(nn.Module):
    input_names = ["tokens", "positions"]
    output_names = ["latent"]

    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder

    def forward(self, tokens, positions):
        encoder = self.encoder
        # Upstream places one register before every token, at the same position.
        registers = encoder.registers[None].expand_as(tokens).to(tokens.dtype)
        x = torch.stack((registers, tokens), dim=2).flatten(1, 2)
        positions = torch.stack((positions, positions), dim=1).flatten(0, 1)
        rotation = encoder.rope_embeddings.freqs_cis[positions].flatten(1, 2).float()
        x = encoder.tok_embeddings(x.to(encoder.tok_embeddings.weight.dtype)).float()
        for layer in encoder.layers:
            normed = layer.attention_norm(x)
            x = x + layer.attention_norm_post(attend(layer.attention, normed, normed, rotation))
            x = x + feed_forward(layer, layer.ffn_norm(x))
        x = x.unflatten(1, (-1, 2))[:, :, 0]
        return encoder.output(encoder.norm(x).to(encoder.output.weight.dtype)).float()


class Decoder(nn.Module):
    input_names = ["sample", "latent", "positions", "timestep"]
    output_names = ["velocity"]

    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder

    def forward(self, sample, latent, positions, timestep):
        decoder = self.decoder
        dtype = decoder.tok_embeddings.weight.dtype
        rotation = decoder.rope_embeddings.freqs_cis[positions].flatten(1, 2).float()
        x = decoder.tok_embeddings(sample.to(dtype)).float()
        t = decoder.t_embedder(timestep.to(dtype)[:, None, None])
        context = decoder.encoder_proj(latent.to(dtype)).float()
        for layer in decoder.layers:
            attended = attend(
                layer.cross_attention,
                layer.cross_attention_x_norm(x, t),
                layer.cross_attention_y_norm(context, t),
                rotation,
            )
            x = x + layer.cross_attention_norm_post(attended)
            normed = layer.attention_norm(x, t)
            x = x + layer.attention_norm_post(attend(layer.attention, normed, normed, rotation))
            x = x + feed_forward(layer, layer.ffn_norm(x, t))
        return decoder.output(decoder.norm(x, t).to(decoder.output.weight.dtype)).float()
