"""
SOTA Unit Tests for AdVisor Multi-Task Prediction Heads
========================================================
Tests for enhanced architecture with:
- Learnable Attention Pooling
- Cross-Task Attention
- Mixture of Experts
- Uncertainty Estimation
- Contrastive Learning
- GradNorm Dynamic Weighting
"""

import pytest
import torch
from model.task_config import SOTATaskConfig, SOTA_CONFIG
from model.task_heads import (
    # Building blocks
    LearnableAttentionPooling,
    CrossTaskAttention,
    MixtureOfExperts,
    UncertaintyHead,
    ContrastiveProjector,
    GradNormLoss,
    InfoNCELoss,
    # Task heads
    PersuasionHeadSOTA,
    PsychographicsHead,
    EmotionHead,
    AudienceHeadSOTA,
    EffectivenessHeadSOTA,
    IndustryHead,
    # Main wrapper
    AdVisorSOTATaskHeads,
)


# Test configuration
BATCH_SIZE = 4
SEQ_LEN = 100
INPUT_DIM = 4096  # Typical LLM hidden size


@pytest.fixture
def hidden_states():
    """Generate dummy hidden states."""
    return torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM)


@pytest.fixture
def config():
    """SOTA task config."""
    return SOTA_CONFIG


# =============================================================================
# BUILDING BLOCKS TESTS
# =============================================================================

class TestLearnableAttentionPooling:
    def test_output_shape(self, hidden_states):
        pooler = LearnableAttentionPooling(INPUT_DIM, num_queries=8)
        pooled, attn_weights = pooler(hidden_states)
        
        assert pooled.shape == (BATCH_SIZE, 8, INPUT_DIM)
        assert attn_weights.shape == (BATCH_SIZE, 8, SEQ_LEN)
    
    def test_attention_sums_to_one(self, hidden_states):
        pooler = LearnableAttentionPooling(INPUT_DIM, num_queries=4)
        _, attn_weights = pooler(hidden_states)
        
        # Attention weights should sum to approximately 1 per query
        sums = attn_weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=0.1)


class TestMixtureOfExperts:
    def test_output_shape(self, config):
        moe = MixtureOfExperts(
            input_dim=config.hidden_dim,
            output_dim=config.hidden_dim,
            num_experts=4
        )
        x = torch.randn(BATCH_SIZE, config.hidden_dim)
        output, router_probs = moe(x)
        
        assert output.shape == (BATCH_SIZE, config.hidden_dim)
        assert router_probs.shape == (BATCH_SIZE, 4)
    
    def test_router_probs_sum_to_one(self, config):
        moe = MixtureOfExperts(
            input_dim=config.hidden_dim,
            output_dim=config.hidden_dim,
            num_experts=4
        )
        x = torch.randn(BATCH_SIZE, config.hidden_dim)
        _, router_probs = moe(x)
        
        sums = router_probs.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(BATCH_SIZE), atol=1e-5)


class TestUncertaintyHead:
    def test_forward(self, config):
        head = UncertaintyHead(
            input_dim=config.hidden_dim,
            output_dim=10,
            mc_samples=5
        )
        x = torch.randn(BATCH_SIZE, config.hidden_dim)
        output = head(x)
        
        assert output.shape == (BATCH_SIZE, 10)
    
    def test_uncertainty_estimation(self, config):
        head = UncertaintyHead(
            input_dim=config.hidden_dim,
            output_dim=10,
            mc_samples=10
        )
        x = torch.randn(BATCH_SIZE, config.hidden_dim)
        mean, std, samples = head.forward_with_uncertainty(x)
        
        assert mean.shape == (BATCH_SIZE, 10)
        assert std.shape == (BATCH_SIZE, 10)
        assert samples.shape == (10, BATCH_SIZE, 10)  # mc_samples first
        assert torch.all(std >= 0)  # Uncertainty is non-negative


class TestContrastiveProjector:
    def test_output_normalized(self):
        projector = ContrastiveProjector(INPUT_DIM, output_dim=128)
        x = torch.randn(BATCH_SIZE, INPUT_DIM)
        output = projector(x)
        
        assert output.shape == (BATCH_SIZE, 128)
        
        # Check L2 normalization
        norms = output.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(BATCH_SIZE), atol=1e-5)


class TestInfoNCELoss:
    def test_loss_computation(self):
        loss_fn = InfoNCELoss(temperature=0.07)
        
        anchor = torch.randn(BATCH_SIZE, 128)
        positive = torch.randn(BATCH_SIZE, 128)
        
        # Normalize
        anchor = F.normalize(anchor, dim=-1)
        positive = F.normalize(positive, dim=-1)
        
        loss = loss_fn(anchor, positive)
        
        assert loss.dim() == 0  # Scalar
        assert loss >= 0


# Need this import for F.normalize in test
import torch.nn.functional as F


# =============================================================================
# TASK HEAD TESTS
# =============================================================================

class TestPersuasionHeadSOTA:
    def test_output_shape(self, hidden_states, config):
        head = PersuasionHeadSOTA(INPUT_DIM, config)
        output = head(hidden_states)
        
        assert "groups" in output
        assert "techniques" in output
        assert "attention_weights" in output
        
        assert output["groups"].shape == (BATCH_SIZE, config.num_persuasion_groups)
        assert output["techniques"].shape == (BATCH_SIZE, config.num_persuasion_techniques)
    
    def test_hierarchical_prediction(self, hidden_states, config):
        head = PersuasionHeadSOTA(INPUT_DIM, config)
        output = head(hidden_states)
        
        # 4 groups (central, peripheral, social, psychological)
        assert output["groups"].shape[1] == 4
        # 20 techniques
        assert output["techniques"].shape[1] == 20


class TestPsychographicsHead:
    def test_output_shape(self, hidden_states, config):
        head = PsychographicsHead(INPUT_DIM, config)
        output = head(hidden_states)
        
        assert output.shape == (BATCH_SIZE, config.num_psychographics)
        assert output.shape == (BATCH_SIZE, 8)  # 8 VALS segments


class TestEmotionHead:
    def test_output_shape(self, hidden_states, config):
        head = EmotionHead(INPUT_DIM, config)
        output = head(hidden_states)
        
        assert "primary" in output
        assert "secondary" in output
        assert "intensity" in output
        
        assert output["primary"].shape == (BATCH_SIZE, config.num_primary_emotions)
        assert output["secondary"].shape == (BATCH_SIZE, config.num_secondary_emotions)
        assert output["intensity"].shape == (BATCH_SIZE, 1)
    
    def test_intensity_in_range(self, hidden_states, config):
        head = EmotionHead(INPUT_DIM, config)
        output = head(hidden_states)
        
        assert torch.all(output["intensity"] >= 0)
        assert torch.all(output["intensity"] <= 1)


class TestAudienceHeadSOTA:
    def test_output_shape(self, hidden_states, config):
        head = AudienceHeadSOTA(INPUT_DIM, config)
        output = head(hidden_states)
        
        assert "age" in output
        assert "gender" in output
        assert "income" in output
        assert "router_probs" in output  # MoE routing
        
        assert output["age"].shape == (BATCH_SIZE, config.num_age_groups)
        assert output["gender"].shape == (BATCH_SIZE, config.num_genders)
        assert output["income"].shape == (BATCH_SIZE, config.num_income_brackets)
        assert output["router_probs"].shape == (BATCH_SIZE, config.num_experts)


class TestEffectivenessHeadSOTA:
    def test_output_shape(self, hidden_states, config):
        head = EffectivenessHeadSOTA(INPUT_DIM, config)
        output = head(hidden_states)
        
        assert "overall" in output
        assert "dimensions" in output
        assert "attention_weights" in output
        
        assert output["overall"].shape == (BATCH_SIZE, 1)
        assert len(output["dimensions"]) == 5  # 5 dimension scores
    
    def test_scores_in_range(self, hidden_states, config):
        head = EffectivenessHeadSOTA(INPUT_DIM, config)
        output = head(hidden_states)
        
        # Overall score should be 1-10
        assert torch.all(output["overall"] >= 1)
        assert torch.all(output["overall"] <= 10)
        
        # Dimension scores should also be 1-10
        for name, score in output["dimensions"].items():
            assert torch.all(score >= 1), f"{name} below 1"
            assert torch.all(score <= 10), f"{name} above 10"


class TestIndustryHead:
    def test_output_shape(self, hidden_states, config):
        head = IndustryHead(INPUT_DIM, config)
        output = head(hidden_states)
        
        assert output.shape == (BATCH_SIZE, config.num_industries)
        assert output.shape == (BATCH_SIZE, 15)  # 15 industries


# =============================================================================
# MAIN WRAPPER TESTS
# =============================================================================

class TestAdVisorSOTATaskHeads:
    def test_forward(self, hidden_states, config):
        task_heads = AdVisorSOTATaskHeads(INPUT_DIM, config)
        outputs = task_heads(hidden_states)
        
        assert "persuasion" in outputs
        assert "psychographics" in outputs
        assert "emotions" in outputs
        assert "audience" in outputs
        assert "effectiveness" in outputs
        assert "industry" in outputs
        assert "contrastive_embedding" in outputs
    
    def test_contrastive_embedding_normalized(self, hidden_states, config):
        task_heads = AdVisorSOTATaskHeads(INPUT_DIM, config)
        outputs = task_heads(hidden_states)
        
        embedding = outputs["contrastive_embedding"]
        norms = embedding.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(BATCH_SIZE), atol=1e-5)
    
    def test_compute_loss(self, hidden_states, config):
        task_heads = AdVisorSOTATaskHeads(INPUT_DIM, config)
        
        # Create comprehensive labels
        labels = {
            "persuasion_groups": torch.rand(BATCH_SIZE, 4),
            "persuasion_techniques": torch.rand(BATCH_SIZE, 20),
            "psychographics": torch.rand(BATCH_SIZE, 8),
            "emotion_primary": torch.randint(0, 8, (BATCH_SIZE,)),
            "emotion_secondary": torch.rand(BATCH_SIZE, config.num_secondary_emotions),
            "audience_age": torch.randint(0, 5, (BATCH_SIZE,)),
            "audience_gender": torch.randint(0, 4, (BATCH_SIZE,)),
            "audience_income": torch.randint(0, 6, (BATCH_SIZE,)),
            "effectiveness": torch.rand(BATCH_SIZE) * 9 + 1,
            "industry": torch.randint(0, 15, (BATCH_SIZE,)),
        }
        
        total_loss, loss_dict = task_heads.compute_loss(hidden_states, labels)
        
        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.dim() == 0  # Scalar
        assert total_loss > 0
        assert "loss_total" in loss_dict
    
    def test_compute_loss_with_contrastive(self, hidden_states, config):
        task_heads = AdVisorSOTATaskHeads(INPUT_DIM, config)
        
        labels = {
            "persuasion_groups": torch.rand(BATCH_SIZE, 4),
            "persuasion_techniques": torch.rand(BATCH_SIZE, 20),
            "psychographics": torch.rand(BATCH_SIZE, 8),
            "emotion_primary": torch.randint(0, 8, (BATCH_SIZE,)),
            "emotion_secondary": torch.rand(BATCH_SIZE, config.num_secondary_emotions),
            "audience_age": torch.randint(0, 5, (BATCH_SIZE,)),
            "audience_gender": torch.randint(0, 4, (BATCH_SIZE,)),
            "audience_income": torch.randint(0, 6, (BATCH_SIZE,)),
            "effectiveness": torch.rand(BATCH_SIZE) * 9 + 1,
            "industry": torch.randint(0, 15, (BATCH_SIZE,)),
        }
        
        # With contrastive pairs
        contrastive_pairs = torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM)
        
        total_loss, loss_dict = task_heads.compute_loss(
            hidden_states, labels, contrastive_pairs=contrastive_pairs
        )
        
        assert "loss_contrastive" in loss_dict


class TestGradNormLoss:
    def test_loss_balancing(self, config):
        gradnorm = GradNormLoss(alpha=1.5)
        
        losses = {
            "task1": torch.tensor(1.0, requires_grad=True),
            "task2": torch.tensor(0.5, requires_grad=True),
            "task3": torch.tensor(2.0, requires_grad=True),
        }
        
        total_loss, weights = gradnorm(losses)
        
        assert total_loss > 0
        assert len(weights) == 3
        assert sum(weights.values()) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
