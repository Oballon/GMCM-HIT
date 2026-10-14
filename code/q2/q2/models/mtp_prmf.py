"""P-RMF strong baseline and the MTP-P-RMF main model.

The public P-RMF code is used as the modelling reference. This implementation
adapts it to aligned length-50 inputs, explicit observation masks and joint
classification/regression. It also avoids shared Transformer layer instances
and uses a numerically stable uncertainty softmax.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 64
    nhead: int = 4
    temporal_layers: int = 1
    global_layers: int = 2
    latent_tokens: int = 8
    dropout: float = 0.20
    freeze_bert: bool = True
    use_local_proxy: bool = True
    learned_gate: bool = True
    proxy_same_time_only: bool = False
    use_global_proxy: bool = True
    # Progressive build-up ablation switches (plan Experiment 1) and the C1
    # fixed-fusion gate.  All default to the full model's behaviour so existing
    # checkpoints and the current runs are byte-for-byte unaffected.
    use_temporal: bool = True
    use_global_fusion: bool = True
    use_uncertainty: bool = True
    fixed_gate_alpha: Optional[float] = None
    # V2: preserve every observed feature exactly and learn the mixture only
    # at missing positions, between same-modality temporal context and the
    # cross-modal proxy. Disabled by default for checkpoint compatibility.
    gate_missing_only: bool = False
    # V3: replace the position-level proxy/gate and the uncertainty weighting
    # with a learned per-sample modality gate on the pooled modality summaries,
    # and adapt the frozen BERT text encoder with LoRA. Disabled by default so
    # all previous checkpoints and runs remain byte-for-byte unaffected.
    use_modality_gate: bool = False
    lora_rank: int = 0
    lora_alpha: float = 16.0


class BertTextEncoder(nn.Module):
    """Lazy Hugging Face BERT wrapper so data utilities do not require it.

    With ``freeze=True`` and ``lora_rank > 0``, low-rank adapters are attached
    to every attention query/value projection. The adapter parameters live on
    this wrapper (``lora_A``/``lora_B``) rather than inside ``bert``, so the
    compact checkpoint logic still excludes only the frozen ``text_encoder.bert.*``
    base while keeping the trainable adapters.
    """

    def __init__(self, model_name_or_path: str, freeze: bool = True, lora_rank: int = 0, lora_alpha: float = 16.0) -> None:
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("transformers is required to construct BertTextEncoder") from exc
        self.bert = AutoModel.from_pretrained(model_name_or_path)
        self.output_dim = int(self.bert.config.hidden_size)
        self.freeze = bool(freeze)
        self.lora_rank = int(lora_rank)
        if self.freeze:
            for parameter in self.bert.parameters():
                parameter.requires_grad_(False)
            self.bert.eval()
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        if self.freeze and self.lora_rank > 0:
            scale = float(lora_alpha) / float(self.lora_rank)
            for layer in self.bert.encoder.layer:
                for name in ("query", "value"):
                    linear = getattr(layer.attention.self, name)
                    A = nn.Parameter(torch.randn(self.lora_rank, linear.in_features) * 0.02)
                    B = nn.Parameter(torch.zeros(linear.out_features, self.lora_rank))
                    self.lora_A.append(A)
                    self.lora_B.append(B)
                    linear.register_forward_hook(self._lora_hook(A, B, scale))

    @staticmethod
    def _lora_hook(A: nn.Parameter, B: nn.Parameter, scale: float):
        def hook(module, inputs, output):
            x = inputs[0]
            delta = torch.matmul(torch.matmul(x, A.t()), B.t()) * scale
            return output + delta.to(output.dtype)

        return hook

    def train(self, mode: bool = True) -> "BertTextEncoder":
        super().train(mode)
        if self.freeze:
            self.bert.eval()
        return self

    def forward(self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor) -> Tensor:
        if self.freeze and len(self.lora_A) == 0:
            context = torch.no_grad()
        else:
            context = torch.enable_grad()
        with context:
            output = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=True,
            ).last_hidden_state
        return output


class IndependentTemporalEncoders(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoders = nn.ModuleList()
        for _ in range(3):
            layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.nhead,
                dim_feedforward=4 * config.d_model,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoders.append(nn.TransformerEncoder(layer, num_layers=config.temporal_layers))

    def forward(self, features: Tensor, content_mask: Tensor) -> Tensor:
        outputs = []
        padding = ~content_mask.bool()
        for modality, encoder in enumerate(self.encoders):
            outputs.append(encoder(features[:, modality], src_key_padding_mask=padding))
        return torch.stack(outputs, dim=1)


class CrossModalTemporalProxy(nn.Module):
    """Generate position-level proxies from every currently observable token."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.d_model, config.nhead, dropout=config.dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, 2 * config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * config.d_model, config.d_model),
        )

    def forward(self, features: Tensor, observed_mask: Tensor) -> Tensor:
        batch, modalities, steps, width = features.shape
        tokens = features.reshape(batch, modalities * steps, width)
        available = observed_mask.reshape(batch, modalities * steps).bool()
        # The configured masks always retain observations, but keep attention
        # finite for malformed or entirely absent samples as a final safeguard.
        no_key = ~available.any(dim=1)
        if no_key.any():
            available = available.clone()
            tokens = tokens.clone()
            available[no_key, 0] = True
            tokens[no_key, 0] = 0.0
        proxy, _ = self.attention(tokens, tokens, tokens, key_padding_mask=~available, need_weights=False)
        proxy = self.norm(proxy + self.ffn(proxy))
        return proxy.reshape(batch, modalities, steps, width)


class ReliabilityGate(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2 * config.d_model + 2, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 1),
        )

    def forward(
        self,
        features: Tensor,
        proxy: Tensor,
        observed_mask: Tensor,
        content_mask: Tensor,
        restrict_to_observed: bool = True,
    ) -> Tensor:
        observed = observed_mask.unsqueeze(-1).to(features.dtype)
        denominator = content_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        coverage = observed_mask.sum(dim=-1).to(features.dtype) / denominator.to(features.dtype)
        coverage = coverage[:, :, None, None].expand(-1, -1, features.shape[2], -1)
        gate = torch.sigmoid(
            self.network(torch.cat((features, proxy, observed, coverage), dim=-1))
        )
        return observed * gate if restrict_to_observed else gate


class LatentTokenPooler(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(config.latent_tokens, config.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=4 * config.d_model,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.global_layers)
        self.count = config.latent_tokens

    def forward(self, sequence: Tensor, content_mask: Tensor) -> Tensor:
        batch = sequence.shape[0]
        tokens = self.tokens.unsqueeze(0).expand(batch, -1, -1)
        source = torch.cat((tokens, sequence), dim=1)
        token_padding = torch.zeros(batch, self.count, dtype=torch.bool, device=sequence.device)
        padding = torch.cat((token_padding, ~content_mask.bool()), dim=1)
        return self.encoder(source, src_key_padding_mask=padding)[:, : self.count]


class GlobalProxyFusion(nn.Module):
    """P-RMF-style uncertainty-weighted global proxy and fusion."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.poolers = nn.ModuleList([LatentTokenPooler(config) for _ in range(3)])
        self.mu = nn.ModuleList([nn.Linear(config.d_model, config.d_model) for _ in range(3)])
        self.logvar = nn.ModuleList([nn.Linear(config.d_model, config.d_model) for _ in range(3)])
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config.d_model, 2 * config.d_model),
                    nn.GELU(),
                    nn.Linear(2 * config.d_model, config.d_model),
                )
                for _ in range(3)
            ]
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=4 * config.d_model,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, num_layers=config.global_layers)
        self.norm = nn.LayerNorm(config.d_model)

    def pool(self, features: Tensor, content_mask: Tensor) -> Tensor:
        return torch.stack(
            [self.poolers[m](features[:, m], content_mask) for m in range(3)], dim=1
        )

    def forward(self, features: Tensor, content_mask: Tensor, observed_mask: Tensor) -> Dict[str, Tensor]:
        latent = self.pool(features, content_mask)
        mu = torch.stack([self.mu[m](latent[:, m]) for m in range(3)], dim=1)
        logvar = torch.stack([self.logvar[m](latent[:, m]) for m in range(3)], dim=1).clamp(-8.0, 8.0)
        if self.training:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            z = mu

        observed_fraction = observed_mask.float().sum(dim=-1) / content_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        if self.config.use_uncertainty:
            uncertainty = 0.5 * logvar.mean(dim=(-1, -2))
            reliability_logits = torch.log(observed_fraction.clamp_min(1e-6)) - uncertainty
        else:
            # A4 ablation: equal modality weights, no coverage/uncertainty term.
            reliability_logits = observed_fraction.new_zeros(observed_fraction.shape)
        weights = torch.softmax(reliability_logits, dim=1)
        proxy = (weights[:, :, None, None] * mu).sum(dim=1)
        reconstruction = torch.stack([decoder(proxy) for decoder in self.decoders], dim=1)

        if self.config.use_global_proxy:
            fusion_tokens = torch.cat((z.reshape(z.shape[0], -1, z.shape[-1]), proxy), dim=1)
        else:
            fusion_tokens = z.reshape(z.shape[0], -1, z.shape[-1])
        fused = self.norm(self.fusion(fusion_tokens).mean(dim=1))
        kl = -0.5 * (1.0 + logvar - mu.square() - logvar.exp()).mean()
        return {
            "fused": fused,
            "latent": latent,
            "global_proxy": proxy,
            "global_reconstruction": reconstruction,
            "global_kl": kl,
            "modality_weights": weights,
        }


class ModalityGateFusion(nn.Module):
    """Learned per-sample modality gate over the pooled modality summaries.

    fused = sum_m softmax(MLP(h_m)) * h_m.  The softmax weights are exposed as
    ``modality_weights`` for Q3's explanation interface, replacing the VAE
    uncertainty weights of the full model.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 1),
        )

    def forward(self, pooled: Tensor) -> Tuple[Tensor, Tensor]:
        logits = self.network(pooled).squeeze(-1)
        weights = torch.softmax(logits, dim=1)
        fused = (weights.unsqueeze(-1) * pooled).sum(dim=1)
        return fused, weights


class MTPPRMF(nn.Module):
    """One implementation supports P-RMF-Block, the full model, and ablations."""

    def __init__(self, text_encoder: nn.Module, text_width: int, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.text_encoder = text_encoder
        d_model = self.config.d_model
        self.projections = nn.ModuleList(
            [nn.Linear(text_width, d_model), nn.Linear(74, d_model), nn.Linear(35, d_model)]
        )
        self.position = nn.Parameter(torch.randn(1, 1, 50, d_model) * 0.02)
        self.modality = nn.Parameter(torch.randn(1, 3, 1, d_model) * 0.02)
        self.availability = nn.Embedding(2, d_model)
        self.temporal = IndependentTemporalEncoders(self.config)
        self.local_proxy = CrossModalTemporalProxy(self.config)
        self.gate = ReliabilityGate(self.config)
        self.global_fusion = GlobalProxyFusion(self.config)
        self.modality_gate = ModalityGateFusion(self.config) if self.config.use_modality_gate else None
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(self.config.dropout))
        self.classification_head = nn.Linear(d_model, 3)
        self.regression_head = nn.Linear(d_model, 1)

    def _raw_features(self, batch: Dict[str, Tensor], clean: bool) -> Tensor:
        input_ids = batch["clean_input_ids"] if clean else batch["input_ids"]
        cached_text = batch.get("clean_text_features")
        if cached_text is None:
            text = self.text_encoder(input_ids, batch["attention_mask"], batch["token_type_ids"])
        elif clean:
            text = cached_text
        else:
            affected = batch["artificial_missing_mask"][:, 0].any(dim=-1)
            if affected.any():
                encoded = self.text_encoder(
                    input_ids[affected],
                    batch["attention_mask"][affected],
                    batch["token_type_ids"][affected],
                )
                text = cached_text.to(encoded.dtype).clone()
                text[affected] = encoded
            else:
                text = cached_text
        text = text.to(self.projections[0].weight.dtype)
        audio = batch["clean_audio"] if clean else batch["audio"]
        vision = batch["clean_vision"] if clean else batch["vision"]
        return torch.stack(
            (
                self.projections[0](text),
                self.projections[1](audio),
                self.projections[2](vision),
            ),
            dim=1,
        )

    def _encode(self, batch: Dict[str, Tensor], clean: bool = False) -> Tensor:
        observed = batch["original_observed_mask"] if clean else batch["observed_mask"]
        features = self._raw_features(batch, clean)
        features = features + self.position + self.modality + self.availability(observed.long())
        if self.config.use_temporal:
            encoded = self.temporal(features, batch["content_mask"])
        else:
            encoded = features
        content = batch["content_mask"][:, None, :, None].to(encoded.dtype)
        return encoded * content

    @staticmethod
    def _same_time_proxy(features: Tensor, observed_mask: Tensor) -> Tensor:
        weights = observed_mask.to(features.dtype).unsqueeze(-1)
        total = (features * weights).sum(dim=1, keepdim=True)
        counts = weights.sum(dim=1, keepdim=True)
        # Exclude the target modality itself, so an observed feature cannot copy itself.
        numerator = total - features * weights
        denominator = counts - weights
        return numerator / denominator.clamp_min(1.0)

    def forward(self, batch: Dict[str, Tensor], compute_clean_targets: Optional[bool] = None) -> Dict[str, Tensor]:
        damaged = self._encode(batch, clean=False)
        proxy = torch.zeros_like(damaged)
        gate = batch["observed_mask"].to(damaged.dtype).unsqueeze(-1)
        repaired = damaged
        if self.config.use_local_proxy:
            if self.config.proxy_same_time_only:
                proxy = self._same_time_proxy(damaged, batch["observed_mask"])
            else:
                proxy = self.local_proxy(damaged, batch["observed_mask"])
            if self.config.fixed_gate_alpha is not None:
                gate = gate * self.config.fixed_gate_alpha
            elif self.config.learned_gate:
                if self.config.gate_missing_only:
                    learned = self.gate(
                        damaged,
                        proxy,
                        batch["observed_mask"],
                        batch["content_mask"],
                        restrict_to_observed=False,
                    )
                    observed = batch["observed_mask"].to(damaged.dtype).unsqueeze(-1)
                    # At observed positions gate=1, so the real feature is
                    # preserved exactly. At missing positions the gate learns
                    # whether temporal same-modality context (high) or the
                    # cross-modal proxy (low) is more reliable.
                    gate = observed + (1.0 - observed) * learned
                else:
                    gate = self.gate(
                        damaged,
                        proxy,
                        batch["observed_mask"],
                        batch["content_mask"],
                    )
            content = batch["content_mask"][:, None, :, None].to(damaged.dtype)
            proxy = proxy * content
            gate = gate * content
            repaired = (gate * damaged + (1.0 - gate) * proxy) * content

        if self.config.use_global_fusion:
            global_output = self.global_fusion(
                repaired, batch["content_mask"], batch["observed_mask"]
            )
            hidden = self.head(global_output["fused"])
        elif self.config.use_modality_gate:
            # V3: independent temporal encoders -> masked time pooling ->
            # learned per-sample modality gate fusion.  ``repaired`` is
            # already content-masked and equals the temporal context because
            # the position-level proxy/gate are disabled for this variant.
            content = batch["content_mask"][:, None, :, None].to(repaired.dtype)
            pooled = (repaired * content).sum(dim=2) / content.sum(dim=2).clamp_min(1.0)
            fused, weights = self.modality_gate(pooled)
            hidden = self.head(fused)
            global_output = {"modality_weights": weights, "fused": fused}
        else:
            # A0-A3 ablation: simple time-pooling then modality pooling, no
            # global proxy fusion.  ``repaired`` is already content-masked.
            content = batch["content_mask"][:, None, :, None].to(repaired.dtype)
            pooled = (repaired * content).sum(dim=2) / content.sum(dim=2).clamp_min(1.0)
            hidden = self.head(pooled.mean(dim=1))
            global_output = {}
        output: Dict[str, Tensor] = {
            "classification_logits": self.classification_head(hidden),
            "regression_prediction": 3.0 * torch.tanh(self.regression_head(hidden).squeeze(-1)),
            "local_proxy": proxy,
            "gate": gate.squeeze(-1),
            **global_output,
        }

        if compute_clean_targets is None:
            compute_clean_targets = self.training and bool(batch["artificial_missing_mask"].any())
        if compute_clean_targets:
            # Targets describe the sample before artificial masking and never
            # receive gradients. Native missing positions remain unsupervised.
            with torch.no_grad():
                clean = self._encode(batch, clean=True)
                if self.config.use_global_fusion:
                    clean_latent = self.global_fusion.pool(clean, batch["content_mask"])
            if self.config.use_local_proxy:
                output["clean_temporal_target"] = clean.detach()
            if self.config.use_global_fusion:
                output["clean_global_target"] = clean_latent.detach()
        return output


class DummyTextEncoder(nn.Module):
    """Small test encoder; real experiments must use BertTextEncoder."""

    def __init__(self, width: int = 32, vocabulary: int = 30522) -> None:
        super().__init__()
        self.output_dim = width
        self.embedding = nn.Embedding(vocabulary, width)

    def forward(self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor) -> Tensor:
        return self.embedding(input_ids) * attention_mask.unsqueeze(-1).to(torch.float32)


def build_model(
    model_name_or_path: str,
    config: Optional[ModelConfig] = None,
    text_encoder: Optional[nn.Module] = None,
) -> MTPPRMF:
    config = config or ModelConfig()
    if text_encoder is None:
        text_encoder = BertTextEncoder(
            model_name_or_path,
            freeze=config.freeze_bert,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
        )
    width = int(getattr(text_encoder, "output_dim"))
    return MTPPRMF(text_encoder, width, config)
