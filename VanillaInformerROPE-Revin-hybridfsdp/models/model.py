"""
models/model.py

CHANGES vs previous version:

1. dec_phase passed to self.decoder():
   Phase-aware block-triangular causal mask in decoder self-attention.

2. enc_phase passed to self.encoder():
   Phase-aware ConvLayer downsampling in encoder distillation.

3. Channel-specific projection heads (when channel_period > 1):
   Replaces single nn.Linear(d_model, c_out) with channel_period
   independent nn.Linear(d_model, c_out) heads. Each prediction step
   is routed to its channel's head using enc_phase.

4. self.label_len stored for decoder label RevIN normalization.

5. channel_period passed to all Attn and ConvLayer constructors.

All changes mirrored identically in InformerStack.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.masking import TriangularCausalMask, ProbMask
from models.encoder import Encoder, EncoderLayer, ConvLayer, EncoderStack
from models.decoder import Decoder, DecoderLayer
from models.attn import FullAttention, ProbAttention, AttentionLayer
from models.embed import DataEmbedding
from utils.RevIN import RevIN


class Informer(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len,
                 factor=5, d_model=512, n_heads=8, e_layers=3, d_layers=2,
                 d_ff=512, dropout=0.0, attn='prob', embed='fixed', freq='h',
                 activation='gelu', output_attention=False, distil=True,
                 mix=True, device=torch.device('cuda:0'), use_revin=True,
                 channel_mix_size=None, channel_period=1, max_len=200000):
        super(Informer, self).__init__()
        self.pred_len = out_len
        self.label_len = label_len
        self.attn = attn
        self.output_attention = output_attention
        self.channel_period = channel_period

        self.enc_embedding = DataEmbedding(
            c_in=enc_in, d_model=d_model, embed_type=embed, freq=freq,
            dropout=dropout, channel_period=channel_period, max_len=max_len
        )
        self.dec_embedding = DataEmbedding(
            c_in=dec_in, d_model=d_model, embed_type=embed, freq=freq,
            dropout=dropout, channel_period=channel_period, max_len=max_len
        )

        Attn = ProbAttention if attn == 'prob' else FullAttention

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        Attn(False, factor, attention_dropout=dropout,
                             output_attention=output_attention,
                             channel_period=channel_period),
                        d_model, n_heads, mix=False),
                    d_model, d_ff, dropout=dropout, activation=activation,
                    channel_mix_size=channel_mix_size,
                ) for _ in range(e_layers)
            ],
            [ConvLayer(d_model, channel_period=channel_period)
             for _ in range(e_layers - 1)] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        Attn(True, factor, attention_dropout=dropout,
                             output_attention=False,
                             channel_period=channel_period),
                        d_model, n_heads, mix=mix),
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout,
                                      output_attention=False,
                                      channel_period=channel_period),
                        d_model, n_heads, mix=False),
                    d_model, d_ff, dropout=dropout, activation=activation,
                    channel_mix_size=channel_mix_size,
                ) for _ in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        # ── CHANGE 2: Channel-specific projection heads ───────────────────
        if channel_period > 1:
            self.channel_projections = nn.ModuleList([
                nn.Linear(d_model, c_out, bias=True)
                for _ in range(channel_period)
            ])
            self.projection = None
        else:
            self.projection = nn.Linear(d_model, c_out, bias=True)
            self.channel_projections = None
        # ──────────────────────────────────────────────────────────────────

        self.use_revin = use_revin
        if use_revin:
            self.revin = RevIN(enc_in, channel_period=channel_period)

    def _channel_project(self, dec_out, enc_phase):
        """
        Apply channel-specific projection heads.

        Args:
            dec_out:    (B, pred_len, d_model)
            enc_phase:  (B,) LongTensor — channel at encoder position 0.
                        Prediction step k has channel (enc_phase + k) % cp.

        Returns:
            (B, pred_len, c_out)
        """
        B, pred_len, d_model = dec_out.shape
        cp = self.channel_period
        c_out = self.channel_projections[0].out_features

        result = torch.zeros(
            B, pred_len, c_out,
            dtype=dec_out.dtype, device=dec_out.device
        )

        k_idx = torch.arange(pred_len, device=dec_out.device)
        channel_at_step = (
            enc_phase.unsqueeze(1) + k_idx.unsqueeze(0)
        ) % cp                                                        # (B, pred_len)

        for ch in range(cp):
            mask = (channel_at_step == ch)                            # (B, pred_len)
            if not mask.any():
                continue
            # Apply ch-th head to all positions, select ch positions
            ch_out = self.channel_projections[ch](dec_out)            # (B, pred_len, c_out)
            result[mask] = ch_out[mask]

        return result

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None,
                enc_phase=None, dec_phase=None):

        if self.use_revin:
            x_enc = self.revin(x_enc, 'norm', enc_phase=enc_phase)

            if self.label_len > 0:
                label_normed = self.revin._normalize(
                    x_dec[:, :self.label_len, :],
                    enc_phase=dec_phase
                )
                x_dec = torch.cat(
                    [label_normed, x_dec[:, self.label_len:, :]], dim=1)

        # Encoder
        enc_out = self.enc_embedding(
            x_enc, x_mark_enc, phase_offset=enc_phase)
        enc_out, attns = self.encoder(
            enc_out, attn_mask=enc_self_mask,
            enc_phase=enc_phase                                       # NEW: phase-aware ConvLayer
        )

        # Decoder — CHANGE 1: pass dec_phase for phase-aware causal mask
        dec_out = self.dec_embedding(
            x_dec, x_mark_dec, phase_offset=dec_phase)
        dec_out = self.decoder(
            dec_out, enc_out,
            x_mask=dec_self_mask,
            cross_mask=dec_enc_mask,
            dec_phase=dec_phase                                       # NEW
        )

        # Slice to prediction portion
        dec_out = dec_out[:, -self.pred_len:, :]                      # (B, pred_len, d_model)

        # ── Projection ────────────────────────────────────────────────────
        if self.channel_projections is not None:
            dec_out = self._channel_project(dec_out, enc_phase)       # CHANGE 2
        else:
            dec_out = self.projection(dec_out)
        # ──────────────────────────────────────────────────────────────────

        if self.use_revin:
            dec_out = self.revin(dec_out, 'denorm', enc_phase=enc_phase)
            if self.output_attention:
                return dec_out, attns
            return dec_out

        if self.output_attention:
            return dec_out, attns
        return dec_out


class InformerStack(nn.Module):
    """
    InformerStack with identical changes to Informer:
    1. dec_phase passed to decoder
    2. Channel-specific projection heads
    """
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len,
                 factor=5, d_model=512, n_heads=8, e_layers=[3, 2, 1],
                 d_layers=2, d_ff=512, dropout=0.0, attn='prob', embed='fixed',
                 freq='h', activation='gelu', output_attention=False,
                 distil=True, mix=True, device=torch.device('cuda:0'),
                 use_revin=True, channel_mix_size=None, channel_period=1,
                 max_len=200000):
        super(InformerStack, self).__init__()
        self.pred_len = out_len
        self.label_len = label_len
        self.attn = attn
        self.output_attention = output_attention
        self.use_revin = use_revin
        self.channel_period = channel_period

        if use_revin:
            self.revin = RevIN(enc_in, channel_period=channel_period)

        self.enc_embedding = DataEmbedding(
            c_in=enc_in, d_model=d_model, embed_type=embed, freq=freq,
            dropout=dropout, channel_period=channel_period, max_len=max_len
        )
        self.dec_embedding = DataEmbedding(
            c_in=dec_in, d_model=d_model, embed_type=embed, freq=freq,
            dropout=dropout, channel_period=channel_period, max_len=max_len
        )

        Attn = ProbAttention if attn == 'prob' else FullAttention
        inp_lens = list(range(len(e_layers)))
        encoders = [
            Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(
                            Attn(False, factor, attention_dropout=dropout,
                                 output_attention=output_attention,
                                 channel_period=channel_period),
                            d_model, n_heads, mix=False),
                        d_model, d_ff, dropout=dropout, activation=activation,
                        channel_mix_size=channel_mix_size,
                    ) for _ in range(el)
                ],
                [ConvLayer(d_model, channel_period=channel_period)
                 for _ in range(el - 1)] if distil else None,
                norm_layer=torch.nn.LayerNorm(d_model)
            ) for el in e_layers
        ]
        self.encoder = EncoderStack(encoders, inp_lens)

        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        Attn(True, factor, attention_dropout=dropout,
                             output_attention=False,
                             channel_period=channel_period),
                        d_model, n_heads, mix=mix),
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout,
                                      output_attention=False,
                                      channel_period=channel_period),
                        d_model, n_heads, mix=False),
                    d_model, d_ff, dropout=dropout, activation=activation,
                    channel_mix_size=channel_mix_size,
                ) for _ in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        # ── Channel-specific projection heads ─────────────────────────────
        if channel_period > 1:
            self.channel_projections = nn.ModuleList([
                nn.Linear(d_model, c_out, bias=True)
                for _ in range(channel_period)
            ])
            self.projection = None
        else:
            self.projection = nn.Linear(d_model, c_out, bias=True)
            self.channel_projections = None
        # ──────────────────────────────────────────────────────────────────

    def _channel_project(self, dec_out, enc_phase):
        """Apply channel-specific projection heads. Identical to Informer."""
        B, pred_len, d_model = dec_out.shape
        cp = self.channel_period
        c_out = self.channel_projections[0].out_features

        result = torch.zeros(
            B, pred_len, c_out,
            dtype=dec_out.dtype, device=dec_out.device
        )

        k_idx = torch.arange(pred_len, device=dec_out.device)
        channel_at_step = (
            enc_phase.unsqueeze(1) + k_idx.unsqueeze(0)
        ) % cp

        for ch in range(cp):
            mask = (channel_at_step == ch)
            if not mask.any():
                continue
            ch_out = self.channel_projections[ch](dec_out)
            result[mask] = ch_out[mask]

        return result

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None,
                enc_phase=None, dec_phase=None):

        if self.use_revin:
            x_enc = self.revin(x_enc, 'norm', enc_phase=enc_phase)

            if self.label_len > 0:
                label_normed = self.revin._normalize(
                    x_dec[:, :self.label_len, :],
                    enc_phase=dec_phase
                )
                x_dec = torch.cat(
                    [label_normed, x_dec[:, self.label_len:, :]], dim=1)

        enc_out = self.enc_embedding(
            x_enc, x_mark_enc, phase_offset=enc_phase)
        enc_out, attns = self.encoder(
            enc_out, attn_mask=enc_self_mask,
            enc_phase=enc_phase                                       # NEW: phase-aware ConvLayer
        )

        dec_out = self.dec_embedding(
            x_dec, x_mark_dec, phase_offset=dec_phase)
        dec_out = self.decoder(
            dec_out, enc_out,
            x_mask=dec_self_mask,
            cross_mask=dec_enc_mask,
            dec_phase=dec_phase                                       # NEW
        )

        # Slice to prediction portion
        dec_out = dec_out[:, -self.pred_len:, :]

        # ── Projection ────────────────────────────────────────────────────
        if self.channel_projections is not None:
            dec_out = self._channel_project(dec_out, enc_phase)
        else:
            dec_out = self.projection(dec_out)
        # ──────────────────────────────────────────────────────────────────

        if self.use_revin:
            dec_out = self.revin(dec_out, 'denorm', enc_phase=enc_phase)
            if self.output_attention:
                return dec_out, attns
            return dec_out

        if self.output_attention:
            return dec_out, attns
        return dec_out
