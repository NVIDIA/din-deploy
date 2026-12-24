# SPDX-License-Identifier: Apache-2.0
"""Text-to-music export wrappers around the released ACE-Step 1.5 Turbo modules (batch size 1)."""

from pathlib import Path

import torch
from diffusers import AutoencoderOobleck
from huggingface_hub import snapshot_download
from torch import nn
from transformers import AutoModel

MODEL_ID = "ACE-Music/Ace-Step1.5"
REVISION = "19671f406d603126926c1b7e2adc169acbcade22"
DIT, TEXT_ENCODER, VAE = "acestep-v15-turbo", "Qwen3-Embedding-0.6B", "vae"
TIMBRE_FRAMES = 750


def download():
    return Path(
        snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=[f"{DIT}/*", f"{TEXT_ENCODER}/*", f"{VAE}/*"])
    )


def load_silence(root):
    return torch.load(root / DIT / "silence_latent.pt", weights_only=True).transpose(1, 2).float()


def load_dit(root, dtype=torch.float32):
    # The checkpoint ships its own modeling code; the pinned revision fixes which code runs.
    return AutoModel.from_pretrained(root / DIT, trust_remote_code=True, dtype=dtype, attn_implementation="sdpa").eval()


def load_text_encoder(root, dtype=torch.float32):
    return AutoModel.from_pretrained(root / TEXT_ENCODER, dtype=dtype, attn_implementation="sdpa").eval()


def load_vae(root):
    return AutoencoderOobleck.from_pretrained(root / VAE, torch_dtype=torch.float32).eval()


def sliding_mask(length, window, device):
    index = torch.arange(length, device=device)
    return ((index[:, None] - index[None]).abs() <= window)[None, None]


class ConditionEncoder(nn.Module):
    """Prompt and lyric token IDs to the sequence that the DiT cross-attends to."""

    input_names = ["text_ids", "lyric_ids"]
    output_names = ["condition"]

    def __init__(self, text_encoder, model, silence):
        super().__init__()
        self.text_encoder = text_encoder
        self.text_projector = model.encoder.text_projector
        self.lyric_encoder = model.encoder.lyric_encoder
        # Text-to-music always uses silence as the timbre reference, so its embedding is a constant.
        reference = silence[:, :TIMBRE_FRAMES].to(self.text_projector.weight.dtype)
        with torch.no_grad():
            timbre, _ = model.encoder.timbre_encoder(reference, torch.zeros(1, dtype=torch.int64))
        self.register_buffer("timbre", timbre.clone())

    def encode_text(self, token_ids):
        encoder = self.text_encoder
        hidden = encoder.embed_tokens(token_ids)
        rotary = encoder.rotary_emb(hidden, torch.arange(token_ids.shape[1], device=hidden.device)[None])
        for layer in encoder.layers:
            hidden = layer(hidden, attention_mask=None, position_embeddings=rotary)
        return self.text_projector(encoder.norm(hidden))

    def encode_lyrics(self, token_ids):
        encoder = self.lyric_encoder
        hidden = encoder.embed_tokens(self.text_encoder.embed_tokens(token_ids))
        length = hidden.shape[1]
        rotary = encoder.rotary_emb(hidden, torch.arange(length, device=hidden.device)[None])
        window = sliding_mask(length, encoder.config.sliding_window, hidden.device)
        for layer in encoder.layers:
            hidden = layer(hidden, rotary, window if layer.attention_type == "sliding_attention" else None)[0]
        return encoder.norm(hidden)

    def forward(self, text_ids, lyric_ids):
        return torch.cat([self.encode_lyrics(lyric_ids), self.timbre, self.encode_text(text_ids)], dim=1).float()


class Transformer(nn.Module):
    """One denoising step: predicts the flow velocity of the audio latents."""

    input_names = ["sample", "timestep", "condition"]
    output_names = ["velocity"]

    def __init__(self, model, silence):
        super().__init__()
        self.decoder = model.decoder
        self.dtype = model.dtype
        # Timestep embeddings stay in FP32: BF16 cannot represent the schedule accurately.
        self.decoder.time_embed.float()
        self.decoder.time_embed_r.float()
        # Without source audio the context is the silence latent plus an all-ones "generate here" mask.
        self.register_buffer("context", torch.cat([silence, torch.ones_like(silence)], dim=-1).to(self.dtype))

    def forward(self, sample, timestep, condition):
        decoder = self.decoder
        embedding, modulation = decoder.time_embed(timestep)
        embedding_r, modulation_r = decoder.time_embed_r(torch.zeros_like(timestep))
        embedding, modulation = (embedding + embedding_r).to(self.dtype), (modulation + modulation_r).to(self.dtype)

        hidden = torch.cat([self.context[:, : sample.shape[1]], sample.to(self.dtype)], dim=-1)
        hidden = decoder.proj_in(hidden)
        condition = decoder.condition_embedder(condition.to(self.dtype))
        length = hidden.shape[1]
        rotary = decoder.rotary_emb(hidden, torch.arange(length, device=hidden.device)[None])
        window = sliding_mask(length, decoder.config.sliding_window, hidden.device)
        for layer in decoder.layers:
            mask = window if layer.attention_type == "sliding_attention" else None
            hidden = layer(hidden, rotary, modulation, mask, encoder_hidden_states=condition)[0]
        shift, scale = (decoder.scale_shift_table + embedding[:, None]).chunk(2, dim=1)
        return decoder.proj_out(decoder.norm_out(hidden) * (1 + scale) + shift).float()


class AudioDecoder(nn.Module):
    """25 Hz latents to 48 kHz stereo audio."""

    input_names = ["latent"]
    output_names = ["audio"]

    def __init__(self, vae):
        super().__init__()
        self.decoder = vae.decoder
        for module in self.decoder.modules():
            if hasattr(module, "weight_g"):
                nn.utils.remove_weight_norm(module)

    def forward(self, latent):
        return self.decoder(latent.transpose(1, 2))
