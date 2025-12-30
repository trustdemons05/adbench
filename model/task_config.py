"""
AdVisor SOTA Task Configuration v2.0
=====================================
Enhanced configuration for research-grade multi-task prediction:

SOTA Features:
- Expanded persuasion taxonomy (20 techniques, hierarchical)
- Psychographic segmentation (VALS framework)
- Industry-specific routing categories
- Emotional granularity (Plutchik's wheel)
- Visual rhetoric categories
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple


@dataclass
class SOTATaskConfig:
    """
    State-of-the-art configuration for multi-task prediction heads.
    Based on advertising research + psychology literature.
    """
    
    # ========================================================================
    # PERSUASION TECHNIQUES (20 categories - hierarchical taxonomy)
    # Based on: Cialdini (2021), Fogg Behavior Model, Elaboration Likelihood
    # ========================================================================
    
    persuasion_techniques: List[str] = field(default_factory=lambda: [
        # Central Route (High Elaboration)
        "logical_appeal",           # Facts, statistics, evidence
        "comparative_advantage",    # Direct product comparison
        "problem_solution",         # Pain point → solution framing
        "demonstration",            # Show product in action
        
        # Peripheral Route (Low Elaboration)  
        "emotional_appeal",         # Joy, sadness, nostalgia triggers
        "humor",                    # Comedy, wit, irony
        "fear_appeal",              # Risk, danger, FOMO
        "aspirational",             # Lifestyle, status, success
        
        # Social Influence (Cialdini)
        "social_proof",             # Testimonials, reviews, popularity
        "authority",                # Expert endorsement, credentials
        "scarcity",                 # Limited time/quantity
        "reciprocity",              # Free value, gifts
        "commitment_consistency",   # Small ask → big ask
        "liking",                   # Attractive/relatable spokesperson
        "unity",                    # Shared identity, tribalism
        
        # Psychological Triggers
        "anchoring",                # Price anchoring, contrast
        "framing",                  # Positive vs negative framing
        "cognitive_ease",           # Simplicity, familiarity
        "loss_aversion",            # What you'll miss/lose
        "bandwagon",                # Everyone's doing it
    ])
    
    # Hierarchical grouping for structured prediction
    persuasion_hierarchy: Dict[str, List[str]] = field(default_factory=lambda: {
        "central_route": ["logical_appeal", "comparative_advantage", "problem_solution", "demonstration"],
        "peripheral_route": ["emotional_appeal", "humor", "fear_appeal", "aspirational"],
        "social_influence": ["social_proof", "authority", "scarcity", "reciprocity", "commitment_consistency", "liking", "unity"],
        "psychological": ["anchoring", "framing", "cognitive_ease", "loss_aversion", "bandwagon"],
    })
    
    # ========================================================================
    # PSYCHOGRAPHIC SEGMENTATION (VALS + Custom)
    # Based on: Strategic Business Insights VALS Framework
    # ========================================================================
    
    psychographic_segments: List[str] = field(default_factory=lambda: [
        # Primary Motivation: Ideals
        "thinkers",                 # Mature, informed, value knowledge
        "believers",                # Traditional, conservative, loyal
        
        # Primary Motivation: Achievement  
        "achievers",                # Goal-oriented, brand-conscious
        "strivers",                 # Trendy, fun-loving, aspirational
        
        # Primary Motivation: Self-Expression
        "experiencers",             # Young, impulsive, variety-seeking
        "makers",                   # Practical, self-sufficient, DIY
        
        # Resource Extremes
        "innovators",               # High resources, sophisticated
        "survivors",                # Low resources, cautious
    ])
    
    # ========================================================================
    # EMOTIONAL MAPPING (Plutchik's Wheel + Advertising Emotions)
    # ========================================================================
    
    emotions_primary: List[str] = field(default_factory=lambda: [
        "joy", "trust", "fear", "surprise",
        "sadness", "disgust", "anger", "anticipation"
    ])
    
    emotions_secondary: List[str] = field(default_factory=lambda: [
        # Combinations of primary emotions
        "love",          # joy + trust
        "submission",    # trust + fear  
        "awe",           # fear + surprise
        "disapproval",   # surprise + sadness
        "remorse",       # sadness + disgust
        "contempt",      # disgust + anger
        "aggressiveness", # anger + anticipation
        "optimism",      # anticipation + joy
        # Advertising-specific
        "nostalgia",     # Complex emotion
        "inspiration",   # Motivation trigger
        "envy",          # Social comparison
        "pride",         # Achievement/ownership
        "relief",        # Problem solved
        "curiosity",     # Information gap
    ])
    
    # ========================================================================
    # VISUAL RHETORIC CATEGORIES
    # Based on: Scott (1994), Phillips & McQuarrie (2004)
    # ========================================================================
    
    visual_rhetoric: List[str] = field(default_factory=lambda: [
        "metaphor",                 # Visual stands for something else
        "metonymy",                 # Part represents whole
        "hyperbole",                # Exaggeration
        "personification",          # Human qualities to objects
        "irony",                    # Opposite meaning
        "juxtaposition",            # Contrasting elements
        "synecdoche",               # Whole represents part
        "repetition",               # Visual patterns
    ])
    
    # ========================================================================
    # INDUSTRY CATEGORIES (for MoE routing)
    # ========================================================================
    
    industries: List[str] = field(default_factory=lambda: [
        "automotive", "technology", "fashion", "beauty", "food_beverage",
        "finance", "healthcare", "travel", "entertainment", "retail",
        "real_estate", "education", "nonprofit", "luxury", "sports"
    ])
    
    # ========================================================================
    # DEMOGRAPHICS (Enhanced)
    # ========================================================================
    
    age_groups: List[str] = field(default_factory=lambda: [
        "gen_z",        # 18-24
        "millennials",  # 25-40
        "gen_x",        # 41-56
        "boomers",      # 57-75
        "silent",       # 76+
    ])
    
    genders: List[str] = field(default_factory=lambda: [
        "male", "female", "non_binary", "all_genders"
    ])
    
    income_brackets: List[str] = field(default_factory=lambda: [
        "budget", "value", "mainstream", "premium", "luxury", "ultra_luxury"
    ])
    
    # ========================================================================
    # MODEL ARCHITECTURE PARAMS
    # ========================================================================
    
    # Attention pooling
    num_query_tokens: int = 8
    attention_heads: int = 8
    
    # Cross-task attention
    cross_task_heads: int = 4
    cross_task_layers: int = 2
    
    # Hidden dimensions
    hidden_dim: int = 1024
    bottleneck_dim: int = 256
    dropout: float = 0.1
    
    # Uncertainty estimation
    mc_dropout_samples: int = 10
    epistemic_uncertainty: bool = True
    
    # Mixture of Experts
    num_experts: int = 4
    expert_capacity: float = 1.25
    
    # Contrastive learning
    contrastive_dim: int = 128
    temperature: float = 0.07
    
    # Dynamic loss weighting (GradNorm)
    use_gradnorm: bool = True
    gradnorm_alpha: float = 1.5
    
    # Loss weights (initial, will be dynamically adjusted)
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "persuasion": 0.20,
        "psychographics": 0.15,
        "emotions": 0.15,
        "audience": 0.15,
        "effectiveness": 0.15,
        "contrastive": 0.10,
        "industry": 0.10,
    })
    
    # ========================================================================
    # COMPUTED PROPERTIES
    # ========================================================================
    
    @property
    def num_persuasion_techniques(self) -> int:
        return len(self.persuasion_techniques)
    
    @property
    def num_persuasion_groups(self) -> int:
        return len(self.persuasion_hierarchy)
    
    @property
    def num_psychographics(self) -> int:
        return len(self.psychographic_segments)
    
    @property
    def num_primary_emotions(self) -> int:
        return len(self.emotions_primary)
    
    @property
    def num_secondary_emotions(self) -> int:
        return len(self.emotions_secondary)
    
    @property
    def num_total_emotions(self) -> int:
        return self.num_primary_emotions + self.num_secondary_emotions
    
    @property
    def num_visual_rhetoric(self) -> int:
        return len(self.visual_rhetoric)
    
    @property
    def num_industries(self) -> int:
        return len(self.industries)
    
    @property
    def num_age_groups(self) -> int:
        return len(self.age_groups)
    
    @property
    def num_genders(self) -> int:
        return len(self.genders)
    
    @property
    def num_income_brackets(self) -> int:
        return len(self.income_brackets)


# Default SOTA configuration
SOTA_CONFIG = SOTATaskConfig()

# Backward compatibility
DEFAULT_CONFIG = SOTA_CONFIG
TaskConfig = SOTATaskConfig
