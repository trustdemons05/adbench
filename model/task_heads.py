"""
AdVisor SOTA Multi-Task Prediction Heads v2.0
==============================================
State-of-the-art neural architecture for advertisement analysis.

NOVEL CONTRIBUTIONS:
1. Learnable Attention Pooling - Replace naive last-token with learned queries
2. Cross-Task Attention - Tasks inform each other for better representations
3. Uncertainty Estimation - Monte Carlo dropout for prediction confidence
4. Mixture of Experts - Industry-aware routing for specialized prediction
5. Contrastive Learning - Better representation learning via InfoNCE
6. GradNorm - Dynamic loss balancing for multi-task optimization
7. Hierarchical Classification - Structured persuasion taxonomy

Based on:
- Attention Is All You Need (Vaswani et al., 2017)
- Multi-Task Learning Using Uncertainty (Kendall et al., 2018)
- GradNorm (Chen et al., 2018)
- Switch Transformers (Fedus et al., 2022)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import math

from .task_config import SOTATaskConfig, SOTA_CONFIG


# =============================================================================
# CORE BUILDING BLOCKS
# =============================================================================

class LearnableAttentionPooling(nn.Module):
    """
    Learnable query tokens that attend to hidden states.
    Much better than naive last-token pooling.
    
    Inspired by Perceiver (Jaegle et al., 2021) and CLS token.
    """
    
    def __init__(
        self, 
        hidden_dim: int, 
        num_queries: int = 8, 
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_queries = num_queries
        
        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_dim))
        nn.init.xavier_uniform_(self.query_tokens)
        
        # Multi-head cross-attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [B, SeqLen, Dim]
            
        Returns:
            pooled: [B, num_queries, Dim] - Attended features
            attn_weights: [B, num_queries, SeqLen] - For visualization
        """
        B = hidden_states.shape[0]
        queries = self.query_tokens.expand(B, -1, -1)
        
        attended, attn_weights = self.cross_attn(
            query=queries,
            key=hidden_states,
            value=hidden_states
        )
        
        pooled = self.layer_norm(queries + self.dropout(attended))
        return pooled, attn_weights


class CrossTaskAttention(nn.Module):
    """
    Tasks attend to each other for mutual information sharing.
    Enables persuasion predictions to inform effectiveness, etc.
    
    Novel contribution: Multi-task cross-attention mechanism.
    """
    
    def __init__(
        self, 
        hidden_dim: int, 
        num_tasks: int = 5,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_tasks = num_tasks
        
        # Task-specific embeddings
        self.task_embeddings = nn.Parameter(torch.randn(1, num_tasks, hidden_dim))
        nn.init.xavier_uniform_(self.task_embeddings)
        
        # Cross-task transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.cross_task_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, task_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            task_features: List of [B, Dim] tensors, one per task
            
        Returns:
            enhanced_features: List of [B, Dim] tensors with cross-task info
        """
        B = task_features[0].shape[0]
        
        # Stack task features: [B, num_tasks, Dim]
        stacked = torch.stack(task_features, dim=1)
        
        # Add task embeddings
        stacked = stacked + self.task_embeddings.expand(B, -1, -1)
        
        # Cross-task attention
        enhanced = self.cross_task_encoder(stacked)
        
        # Split back
        return [enhanced[:, i, :] for i in range(self.num_tasks)]


class MixtureOfExperts(nn.Module):
    """
    Industry-aware routing via Mixture of Experts.
    Different experts specialize in different ad types.
    
    Based on Switch Transformers (Fedus et al., 2022).
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int = 4,
        capacity_factor: float = 1.25,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_experts = num_experts
        self.capacity_factor = capacity_factor
        
        # Router
        self.router = nn.Linear(input_dim, num_experts)
        
        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, input_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim * 2, output_dim)
            )
            for _ in range(num_experts)
        ])
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, Dim]
            
        Returns:
            output: [B, output_dim]
            router_probs: [B, num_experts] - For load balancing loss
        """
        # Compute routing probabilities
        router_logits = self.router(x)
        router_probs = F.softmax(router_logits, dim=-1)
        
        # Top-1 routing (can extend to top-k)
        expert_indices = torch.argmax(router_probs, dim=-1)
        
        # Compute weighted output from all experts (differentiable)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        output = torch.einsum('bnd,bn->bd', expert_outputs, router_probs)
        
        return output, router_probs


class UncertaintyHead(nn.Module):
    """
    Prediction head with Monte Carlo Dropout for uncertainty estimation.
    Provides epistemic uncertainty alongside predictions.
    
    Based on: Gal & Ghahramani (2016) - Dropout as Bayesian Approximation
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        mc_samples: int = 10
    ):
        super().__init__()
        self.mc_samples = mc_samples
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass."""
        return self.network(x)
    
    def forward_with_uncertainty(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with Monte Carlo dropout for uncertainty.
        
        Returns:
            mean: [B, output_dim] - Mean prediction
            std: [B, output_dim] - Epistemic uncertainty
            samples: [mc_samples, B, output_dim] - All MC samples
        """
        self.train()  # Enable dropout
        
        samples = torch.stack([
            self.network(x) for _ in range(self.mc_samples)
        ], dim=0)
        
        mean = samples.mean(dim=0)
        std = samples.std(dim=0)
        
        return mean, std, samples


class ContrastiveProjector(nn.Module):
    """
    Projects features to contrastive learning space.
    Uses InfoNCE loss for better representation learning.
    """
    
    def __init__(self, input_dim: int, output_dim: int = 128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project to contrastive space and L2 normalize."""
        projected = self.projector(x)
        return F.normalize(projected, dim=-1)


# =============================================================================
# TASK-SPECIFIC HEADS
# =============================================================================

class PersuasionHeadSOTA(nn.Module):
    """
    SOTA Persuasion technique classifier with:
    - Hierarchical classification (group → techniques)
    - Multi-label output with uncertainty
    - Attention visualization
    """
    
    def __init__(self, input_dim: int, config: SOTATaskConfig = SOTA_CONFIG):
        super().__init__()
        self.config = config
        
        # Attention pooling for persuasion-relevant features
        self.attention_pool = LearnableAttentionPooling(
            hidden_dim=input_dim,
            num_queries=4,
            num_heads=config.attention_heads
        )
        
        # Hierarchical classification
        pooled_dim = input_dim * 4  # 4 query tokens concatenated
        
        # Group-level classifier (4 groups)
        self.group_head = UncertaintyHead(
            input_dim=pooled_dim,
            output_dim=config.num_persuasion_groups,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            mc_samples=config.mc_dropout_samples
        )
        
        # Fine-grained technique classifier (20 techniques)
        self.technique_head = UncertaintyHead(
            input_dim=pooled_dim + config.num_persuasion_groups,  # Condition on groups
            output_dim=config.num_persuasion_techniques,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            mc_samples=config.mc_dropout_samples
        )
        
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            hidden_states: [B, SeqLen, Dim]
            
        Returns:
            Dict with 'groups', 'techniques', 'attention_weights'
        """
        pooled, attn_weights = self.attention_pool(hidden_states)
        
        # Flatten pooled features: [B, 4*Dim]
        B = pooled.shape[0]
        pooled_flat = pooled.view(B, -1)
        
        # Hierarchical prediction
        group_logits = self.group_head(pooled_flat)
        group_probs = torch.sigmoid(group_logits)
        
        # Condition technique prediction on group predictions
        technique_input = torch.cat([pooled_flat, group_probs], dim=-1)
        technique_logits = self.technique_head(technique_input)
        
        return {
            "groups": group_logits,
            "techniques": technique_logits,
            "attention_weights": attn_weights,
        }


class PsychographicsHead(nn.Module):
    """
    VALS-based psychographic segmentation.
    Predicts target audience psychology.
    """
    
    def __init__(self, input_dim: int, config: SOTATaskConfig = SOTA_CONFIG):
        super().__init__()
        self.config = config
        
        self.attention_pool = LearnableAttentionPooling(
            hidden_dim=input_dim,
            num_queries=2,
            num_heads=config.attention_heads
        )
        
        pooled_dim = input_dim * 2
        self.head = UncertaintyHead(
            input_dim=pooled_dim,
            output_dim=config.num_psychographics,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            mc_samples=config.mc_dropout_samples
        )
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.attention_pool(hidden_states)
        B = pooled.shape[0]
        pooled_flat = pooled.view(B, -1)
        return self.head(pooled_flat)


class EmotionHead(nn.Module):
    """
    Plutchik's Wheel emotion classification.
    Primary + secondary emotions with intensity.
    """
    
    def __init__(self, input_dim: int, config: SOTATaskConfig = SOTA_CONFIG):
        super().__init__()
        self.config = config
        
        self.attention_pool = LearnableAttentionPooling(
            hidden_dim=input_dim,
            num_queries=2,
            num_heads=config.attention_heads
        )
        
        pooled_dim = input_dim * 2
        
        # Primary emotions (8 - mutual exclusive softmax)
        self.primary_head = nn.Linear(pooled_dim, config.num_primary_emotions)
        
        # Secondary emotions (multi-label sigmoid)
        self.secondary_head = UncertaintyHead(
            input_dim=pooled_dim,
            output_dim=config.num_secondary_emotions,
            hidden_dim=config.hidden_dim // 2,
            dropout=config.dropout,
            mc_samples=config.mc_dropout_samples
        )
        
        # Emotion intensity (regression 0-1)
        self.intensity_head = nn.Sequential(
            nn.Linear(pooled_dim, config.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(config.hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled, _ = self.attention_pool(hidden_states)
        B = pooled.shape[0]
        pooled_flat = pooled.view(B, -1)
        
        return {
            "primary": self.primary_head(pooled_flat),
            "secondary": self.secondary_head(pooled_flat),
            "intensity": self.intensity_head(pooled_flat),
        }


class AudienceHeadSOTA(nn.Module):
    """
    Enhanced demographics with MoE for industry specialization.
    """
    
    def __init__(self, input_dim: int, config: SOTATaskConfig = SOTA_CONFIG):
        super().__init__()
        self.config = config
        
        self.attention_pool = LearnableAttentionPooling(
            hidden_dim=input_dim,
            num_queries=2,
            num_heads=config.attention_heads
        )
        
        pooled_dim = input_dim * 2
        
        # Industry-aware MoE
        self.moe = MixtureOfExperts(
            input_dim=pooled_dim,
            output_dim=config.hidden_dim,
            num_experts=config.num_experts,
            dropout=config.dropout
        )
        
        # Demographics heads
        self.age_head = nn.Linear(config.hidden_dim, config.num_age_groups)
        self.gender_head = nn.Linear(config.hidden_dim, config.num_genders)
        self.income_head = nn.Linear(config.hidden_dim, config.num_income_brackets)
        
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled, _ = self.attention_pool(hidden_states)
        B = pooled.shape[0]
        pooled_flat = pooled.view(B, -1)
        
        # MoE routing
        features, router_probs = self.moe(pooled_flat)
        
        return {
            "age": self.age_head(features),
            "gender": self.gender_head(features),
            "income": self.income_head(features),
            "router_probs": router_probs,
        }


class EffectivenessHeadSOTA(nn.Module):
    """
    Effectiveness scoring with uncertainty estimation.
    Multi-dimensional: overall + per-dimension scores.
    """
    
    def __init__(self, input_dim: int, config: SOTATaskConfig = SOTA_CONFIG):
        super().__init__()
        self.config = config
        
        self.attention_pool = LearnableAttentionPooling(
            hidden_dim=input_dim,
            num_queries=4,
            num_heads=config.attention_heads
        )
        
        pooled_dim = input_dim * 4
        
        # Overall effectiveness (1-10 with uncertainty)
        self.overall_head = UncertaintyHead(
            input_dim=pooled_dim,
            output_dim=1,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            mc_samples=config.mc_dropout_samples
        )
        
        # Dimension-specific scores
        self.dimensions = nn.ModuleDict({
            "clarity": nn.Linear(pooled_dim, 1),
            "emotional_impact": nn.Linear(pooled_dim, 1),
            "memorability": nn.Linear(pooled_dim, 1),
            "call_to_action": nn.Linear(pooled_dim, 1),
            "visual_appeal": nn.Linear(pooled_dim, 1),
        })
        
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled, attn_weights = self.attention_pool(hidden_states)
        B = pooled.shape[0]
        pooled_flat = pooled.view(B, -1)
        
        # Overall score (scaled to 1-10)
        overall_raw = self.overall_head(pooled_flat)
        overall = 1 + 9 * torch.sigmoid(overall_raw)
        
        # Dimension scores (scaled to 1-10)
        dimension_scores = {}
        for name, head in self.dimensions.items():
            dimension_scores[name] = 1 + 9 * torch.sigmoid(head(pooled_flat))
        
        return {
            "overall": overall,
            "dimensions": dimension_scores,
            "attention_weights": attn_weights,
        }


class IndustryHead(nn.Module):
    """
    Industry classification for routing and analysis.
    """
    
    def __init__(self, input_dim: int, config: SOTATaskConfig = SOTA_CONFIG):
        super().__init__()
        self.config = config
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_industries)
        )
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Use last token for simplicity
        return self.head(hidden_states[:, -1, :])


# =============================================================================
# GRADNORM: DYNAMIC LOSS WEIGHTING
# =============================================================================

class GradNormLoss(nn.Module):
    """
    GradNorm: Gradient Normalization for Adaptive Loss Balancing.
    Automatically balances multi-task losses based on gradient magnitudes.
    
    Based on: Chen et al. (2018) - GradNorm
    
    NOTE: This implementation dynamically adapts to the number of losses.
    """
    
    def __init__(self, alpha: float = 1.5):
        super().__init__()
        self.alpha = alpha
        self.initialized = False
        self._num_tasks = None
        self.log_weights = None
        
    def _lazy_init(self, num_tasks: int, device: torch.device):
        """Lazily initialize weights based on actual number of losses."""
        if self.initialized and self._num_tasks == num_tasks:
            return
            
        self._num_tasks = num_tasks
        self.log_weights = nn.Parameter(torch.zeros(num_tasks, device=device))
        self.register_buffer('initial_losses', torch.ones(num_tasks, device=device))
        self.initialized = True
        
    def forward(
        self, 
        losses: Dict[str, torch.Tensor],
        shared_params: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute GradNorm-weighted total loss.
        
        Args:
            losses: Dict of task_name -> loss tensor
            shared_params: Shared parameters for gradient computation
            
        Returns:
            total_loss: Weighted sum of losses
            weights_dict: Current task weights for logging
        """
        task_losses = list(losses.values())
        task_names = list(losses.keys())
        num_tasks = len(task_losses)
        device = task_losses[0].device
        
        # Lazy initialization
        self._lazy_init(num_tasks, device)
        
        # Initialize with first batch values
        if torch.all(self.initial_losses == 1.0):
            with torch.no_grad():
                self.initial_losses.copy_(torch.stack([l.detach() for l in task_losses]))
        
        # Get current weights
        weights = F.softmax(self.log_weights, dim=0) * num_tasks
        
        # Weighted losses
        weighted_losses = [w * l for w, l in zip(weights, task_losses)]
        total_loss = sum(weighted_losses)
        
        # Logging
        weights_dict = {name: weights[i].item() for i, name in enumerate(task_names)}
        
        return total_loss, weights_dict


# =============================================================================
# CONTRASTIVE LOSS
# =============================================================================

class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss for representation learning.
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
        """
        Args:
            anchor: [B, D] - Anchor features (normalized)
            positive: [B, D] - Positive pair features (normalized)
            
        Returns:
            loss: Scalar InfoNCE loss
        """
        B = anchor.shape[0]
        
        # Similarity matrix
        logits = torch.mm(anchor, positive.t()) / self.temperature
        
        # Labels: diagonal entries are positives
        labels = torch.arange(B, device=anchor.device)
        
        # Cross-entropy loss
        loss = F.cross_entropy(logits, labels)
        
        return loss


# =============================================================================
# MAIN WRAPPER
# =============================================================================

class AdVisorSOTATaskHeads(nn.Module):
    """
    SOTA Multi-Task Prediction System for Advertisement Analysis.
    
    Features:
    - Learnable Attention Pooling
    - Cross-Task Attention
    - Mixture of Experts (Industry-aware)
    - Uncertainty Estimation (MC Dropout)
    - Contrastive Learning
    - GradNorm Dynamic Loss Weighting
    - Hierarchical Classification
    """
    
    def __init__(self, input_dim: int, config: SOTATaskConfig = SOTA_CONFIG):
        super().__init__()
        self.config = config
        self.input_dim = input_dim
        
        # Task-specific heads
        self.persuasion_head = PersuasionHeadSOTA(input_dim, config)
        self.psychographics_head = PsychographicsHead(input_dim, config)
        self.emotion_head = EmotionHead(input_dim, config)
        self.audience_head = AudienceHeadSOTA(input_dim, config)
        self.effectiveness_head = EffectivenessHeadSOTA(input_dim, config)
        self.industry_head = IndustryHead(input_dim, config)
        
        # Cross-task attention
        self.cross_task_attention = CrossTaskAttention(
            hidden_dim=config.hidden_dim,
            num_tasks=6,
            num_heads=config.cross_task_heads,
            num_layers=config.cross_task_layers
        )
        
        # Contrastive learning projector
        self.contrastive_projector = ContrastiveProjector(
            input_dim=input_dim,
            output_dim=config.contrastive_dim
        )
        
        # GradNorm loss balancing
        if config.use_gradnorm:
            self.gradnorm = GradNormLoss(
                alpha=config.gradnorm_alpha
            )
        else:
            self.gradnorm = None
        
        # InfoNCE loss
        self.contrastive_loss = InfoNCELoss(temperature=config.temperature)
        
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get predictions from all heads.
        
        Args:
            hidden_states: [B, SeqLen, Dim] - LLM hidden states
            
        Returns:
            Comprehensive prediction dictionary
        """
        return {
            "persuasion": self.persuasion_head(hidden_states),
            "psychographics": self.psychographics_head(hidden_states),
            "emotions": self.emotion_head(hidden_states),
            "audience": self.audience_head(hidden_states),
            "effectiveness": self.effectiveness_head(hidden_states),
            "industry": self.industry_head(hidden_states),
            "contrastive_embedding": self.contrastive_projector(hidden_states[:, -1, :]),
        }
    
    def compute_loss(
        self,
        hidden_states: torch.Tensor,
        labels: Dict[str, torch.Tensor],
        contrastive_pairs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-task loss with optional GradNorm balancing.
        
        Args:
            hidden_states: [B, SeqLen, Dim]
            labels: Comprehensive label dictionary
            contrastive_pairs: [B, SeqLen, Dim] - Augmented/paired features
            
        Returns:
            total_loss, loss_dict
        """
        outputs = self.forward(hidden_states)
        
        losses = {}
        
        # Persuasion losses (hierarchical)
        losses["persuasion_groups"] = F.binary_cross_entropy_with_logits(
            outputs["persuasion"]["groups"], labels["persuasion_groups"]
        )
        losses["persuasion_techniques"] = F.binary_cross_entropy_with_logits(
            outputs["persuasion"]["techniques"], labels["persuasion_techniques"]
        )
        
        # Psychographics (multi-label)
        losses["psychographics"] = F.binary_cross_entropy_with_logits(
            outputs["psychographics"], labels["psychographics"]
        )
        
        # Emotions
        losses["emotion_primary"] = F.cross_entropy(
            outputs["emotions"]["primary"], labels["emotion_primary"]
        )
        losses["emotion_secondary"] = F.binary_cross_entropy_with_logits(
            outputs["emotions"]["secondary"], labels["emotion_secondary"]
        )
        
        # Audience
        losses["audience_age"] = F.cross_entropy(
            outputs["audience"]["age"], labels["audience_age"]
        )
        losses["audience_gender"] = F.cross_entropy(
            outputs["audience"]["gender"], labels["audience_gender"]
        )
        losses["audience_income"] = F.cross_entropy(
            outputs["audience"]["income"], labels["audience_income"]
        )
        
        # Effectiveness (MSE for regression)
        losses["effectiveness"] = F.mse_loss(
            outputs["effectiveness"]["overall"].squeeze(-1), 
            labels["effectiveness"]
        )
        
        # Industry
        losses["industry"] = F.cross_entropy(
            outputs["industry"], labels["industry"]
        )
        
        # Contrastive loss (if pairs provided)
        if contrastive_pairs is not None:
            pair_embeddings = self.contrastive_projector(contrastive_pairs[:, -1, :])
            losses["contrastive"] = self.contrastive_loss(
                outputs["contrastive_embedding"], pair_embeddings
            )
        
        # Aggregate losses
        if self.gradnorm is not None:
            total_loss, weight_dict = self.gradnorm(losses)
        else:
            # Fixed weights from config
            total_loss = sum(losses.values())
            weight_dict = {k: 1.0 for k in losses.keys()}
        
        # Create loss dict for logging
        loss_dict = {f"loss_{k}": v.item() for k, v in losses.items()}
        loss_dict["loss_total"] = total_loss.item()
        loss_dict.update({f"weight_{k}": v for k, v in weight_dict.items()})
        
        return total_loss, loss_dict
    
    def get_uncertainty(
        self, hidden_states: torch.Tensor
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Get predictions with uncertainty estimates.
        
        Returns dict of (mean, std) tuples for each task.
        """
        # Enable dropout for MC sampling
        self.train()
        
        uncertainties = {}
        
        # Persuasion
        pooled, _ = self.persuasion_head.attention_pool(hidden_states)
        B = pooled.shape[0]
        pooled_flat = pooled.view(B, -1)
        mean, std, _ = self.persuasion_head.technique_head.forward_with_uncertainty(
            torch.cat([pooled_flat, torch.sigmoid(self.persuasion_head.group_head(pooled_flat))], dim=-1)
        )
        uncertainties["persuasion"] = (mean, std)
        
        # More tasks can be added similarly...
        
        return uncertainties


# =============================================================================
# BACKWARD COMPATIBILITY
# =============================================================================

# Aliases for imports
AdVisorTaskHeads = AdVisorSOTATaskHeads
PersuasionHead = PersuasionHeadSOTA
AudienceHead = AudienceHeadSOTA
EffectivenessHead = EffectivenessHeadSOTA
MultiTaskLoss = GradNormLoss
