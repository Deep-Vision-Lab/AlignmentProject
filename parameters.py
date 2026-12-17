"""Configuration for the standalone pipeline. No architecture environment variables."""
from dataclasses import dataclass


@dataclass
class Config:
    dataset_type: str = 'auto'
    additional_datasets: str = ''  # comma-separated extra line-dataset roots; saved for exact split replay
    preprocessing_mode: str = 'legacy'  # legacy replays old flags; p0 fixed, p1 original, p2 fixed-height
    image_height: int = 128
    image_width: int = 1024
    preserve_aspect_ratio: bool = False
    original_image_size: bool = False  # keep both cropped source dimensions; opt-in for new runs
    variable_width_images: bool = False
    variable_length_windows: bool = False
    grayscale: bool = True
    crop: str = 'auto'
    binarize: bool = False
    paired: bool = False
    train_ratio: float = .8
    val_ratio: float = .1
    test_ratio: float = .1
    split_mode: str = 'group'
    split_seed: int = 42
    balance_books: bool = True  # False keeps every line in each page-safe split
    augmentation: bool = True
    window_width: int = 32
    window_stride: int = 16
    alignment_loss: str = 'soft_dtw'  # legacy or padding/space-aware soft_drop_dtw
    enable_padding_drop: bool = False
    padding_drop_cost: float = 0.0
    enable_space_drop: bool = False
    space_drop_cost: float = .1
    text_drop_cost: float = 4.0  # above log(37)=3.61 in current fitted inventory; tune on validation
    space_detection_mode: str = 'foreground_ratio'
    space_foreground_threshold: float = .05
    enable_positive_coverage_constraint: bool = False
    min_positive_text_coverage: float = .9
    cnn_type: str = 'resnet18'
    cnn_pretrained: bool = True
    cnn_layers: int = 3  # simple-CNN depth only; ResNet18 stays fixed
    transformer_type: str = 'tiny'
    transformer_layers: int = 0  # 0 uses the preset depth.
    transformer_heads: int = 0  # 0 uses the preset head count.
    use_positional_encoding: bool = False
    attention_mode: str = 'global'
    attention_radius: int = 4
    positional_encoding: str = 'legacy'  # old bool setting; none, absolute, relative_bias
    relative_bias_max_distance: int = 128
    learnable_residual_gates: bool = False
    residual_gate_init: float = .1
    alignment_embedding: str = 'fused'  # fused, context, or projected character
    character_projection_dim: int = 96
    font_projection_dim: int = 32
    disentangled_font_mode: str = 'disabled'  # disabled, normal, adversarial, both
    normal_font_weight: float = 0.0
    adversarial_font_weight: float = 0.0
    normal_font_level: str = 'line'
    adversarial_font_level: str = 'window'
    adversarial_font_pooling: str = 'window'  # window or masked sequence GRU
    adversarial_gru_hidden_dim: int = 128
    adversarial_gru_layers: int = 2
    font_pooling: str = 'mean'
    embedding_dim: int = 128
    local_dropout: float = .10
    transformer_dropout: float = 0.
    fusion_mode: str = 'concat'
    use_gated_fusion: int = 0
    rtl: bool = True
    text_embedding_seed: int = 1234
    text_vocab_size: int = 4096
    text_embedding_mode: str = 'random'  # random preserves legacy checkpoints; dct is fixed orthogonal
    character_subspace_mode: str = 'none'  # dct restricts the visual character vectors
    positive_dtw_weight: float = 1.0
    negative_dtw_weight: float = 0.0
    enable_negative_samples: bool = True  # legacy weight/type settings still decide whether generation is active
    negative_margin: float = .20
    # Weight is the single enable switch: zero means no generation/alignment.
    negative_count: int = 3
    hard_negative_k: int = 2  # lowest alignment energies among generated candidates
    negative_loss_type: str = 'ranking'  # ranking/absolute=legacy; hybrid_typed=type-specific supervision
    strong_negative_count: int = 2
    local_substitution_count: int = 1
    order_negative_count: int = 1
    strong_negative_weight: float = .5
    wrong_letter_weight: float = .5
    order_negative_weight: float = .25
    strong_negative_severity: float = .75
    local_substitution_severity: float = .30
    order_margin: float = .20
    # Initial diagnostic values: 16 validation lines from the available
    # 2026-10-01 checkpoint had median aligned positive NLL 1.08 and 64
    # corrupted negatives had median NLL 1.69 (uniform 37-letter NLL = 3.61).
    # Tune on validation only; these are not claimed optimal/calibrated.
    negative_target_min: float = 1.5
    negative_target_max: float = 2.5
    negative_target_mode: str = 'fixed'  # old checkpoints retain fixed thresholds
    negative_target_min_ratio: float = .70
    negative_target_max_ratio: float = 1.00
    negative_softness: float = .10  # NLL-scale softplus hinge smoothing
    ranking_aux_weight: float = 0.0  # only with absolute; not multiplied by negative_dtw_weight
    wrong_letter_unlikelihood_weight: float = 0.0  # substitution-only positive-occupancy auxiliary
    negative_operations: str = 'substitute,adjacent,blocks,words,shift,shuffle'
    negative_severity: float = .35
    negative_seed: int = 42
    negative_warmup_epochs: int = 0
    negative_curriculum_epochs: int = 5
    alignment_objective: str = 'dtw'  # optional standalone CTC experiment
    ctc_blank_logit: float = 0.
    alphabet_inventory: str = ''  # empty preserves historical per-line alphabet extension
    sigreg_weight: float = 0.0
    sigreg_sketch_dim: int = 1024
    sigreg_num_knots: int = 17
    sigreg_min_samples: int = 32
    dtw_gamma: float = .05
    vertical_penalty: float = .05
    horizontal_penalty: float = .30
    position_prior: float = .15
    competition_temperature: float = .10
    disable_horizontal_when_feasible: bool = True
    dtw_cost_mode: str = 'full_alphabet_nll'
    dtw_normalization: str = 'legacy'  # old total/(T+L); explicit aligned_mean for new runs
    space_mode: str = 'off'  # old letter-only checkpoints remain unchanged
    space_skip_penalty_ratio: float = 1.0  # skip cost = ratio * log(effective alphabet size)
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 2e-5
    weight_decay: float = 0.
    num_workers: int = 4
    use_amp: bool = True
    seed: int = 42
    font_adversarial: bool = False
    font_loss_weight: float = 0.1
    font_grl_lambda: float = 1.0
    font_grl_schedule: str = 'dann'  # constant, linear, or DANN sigmoid
    font_feature_source: str = 'local'  # local, context, fused, local_fused
    font_local_head_weight: float = 1.0
    font_context_head_weight: float = 1.0
    font_classifier_hidden_dim: int = 128
    font_domain_names: str = ''  # resolved from training split and saved in checkpoint
    font_blank_confidence: float = .8
    font_min_ink_pixels: int = 8  # retain small coherent dot-like marks above sensor noise
    balance_font_domains: bool = False  # same balanced sampler can be used for baseline
    local_positive_dtw_weight: float = 0.0
    checkpoint_selection: str = 'validation_loss'  # or cross_font_dice with reviewed masks


def resolve_preprocessing_mode(config):
    """Resolve explicit geometry without reinterpreting older checkpoints."""
    from dataclasses import replace
    mode = config.preprocessing_mode
    if mode == 'legacy':
        return config
    if mode not in {'p0', 'p1', 'p2'}:
        raise ValueError('preprocessing_mode must be legacy, p0, p1 or p2')
    variable = mode in {'p1', 'p2'}
    return replace(config, preserve_aspect_ratio=variable,
                   variable_width_images=variable, variable_length_windows=variable,
                   original_image_size=mode == 'p1')


def validate_objective(config):
    import math
    if config.preprocessing_mode not in {'legacy', 'p0', 'p1', 'p2'}:
        raise ValueError('preprocessing_mode must be legacy, p0, p1 or p2')
    if config.preprocessing_mode != 'legacy' and resolve_preprocessing_mode(config) != config:
        raise ValueError('Preprocessing mode must be resolved before validation')
    if (config.font_loss_weight < 0 or not math.isfinite(config.font_loss_weight)
            or config.font_grl_lambda < 0 or not math.isfinite(config.font_grl_lambda)
            or config.font_grl_schedule not in {'constant', 'linear', 'dann'}
            or config.font_feature_source not in {'disabled', 'local', 'context', 'both', 'fused', 'local_fused'}
            or any(not math.isfinite(x) or x < 0 for x in
                   (config.font_local_head_weight, config.font_context_head_weight))
            or config.font_classifier_hidden_dim < 1
            or not 0 <= config.font_blank_confidence <= 1
            or config.font_min_ink_pixels < 1
            or not math.isfinite(config.local_positive_dtw_weight)
            or config.local_positive_dtw_weight < 0
            or config.checkpoint_selection not in {'validation_loss', 'cross_font_dice'}):
        raise ValueError('Invalid font-adversarial configuration')
    if (config.attention_mode not in {'global', 'local'} or config.attention_radius < 1
            or config.relative_bias_max_distance < config.attention_radius
            or not math.isfinite(config.residual_gate_init) or config.residual_gate_init < 0
            or config.positional_encoding not in {'legacy', 'none', 'absolute', 'relative_bias'}
            or config.positional_encoding != 'legacy' and config.use_positional_encoding
            or config.alignment_embedding not in {'fused', 'context', 'character'}
            or (config.fusion_mode == 'none') != (config.alignment_embedding in {'context', 'character'})):
        raise ValueError('Invalid attention, position or alignment representation configuration')
    if (config.character_projection_dim < 1 or config.font_projection_dim < 1
            or config.disentangled_font_mode not in {'disabled', 'normal', 'adversarial', 'both'}
            or config.normal_font_level not in {'line', 'window'}
            or config.adversarial_font_level not in {'line', 'window'}
            or config.adversarial_font_pooling not in {'window', 'gru'}
            or config.adversarial_gru_hidden_dim < 1 or config.adversarial_gru_layers < 1
            or config.font_pooling != 'mean'
            or any(not math.isfinite(x) or x < 0 for x in
                   (config.normal_font_weight, config.adversarial_font_weight))):
        raise ValueError('Invalid disentangled projection or font-head configuration')
    if config.text_embedding_mode not in {'random', 'dct'} or config.character_subspace_mode not in {'none', 'dct'}:
        raise ValueError('Invalid text embedding or character subspace mode')
    if config.text_embedding_mode == 'dct':
        from text_embedding import ARABIC_LETTERS, dct_character_basis
        dct_character_basis(config.character_projection_dim if config.alignment_embedding == 'character'
                            else config.embedding_dim, config.alphabet_inventory or ARABIC_LETTERS)
    if config.character_subspace_mode == 'dct' and (config.alignment_embedding != 'character' or
                                                      config.text_embedding_mode != 'dct'):
        raise ValueError('DCT character subspace requires character alignment and DCT text embeddings')
    if config.adversarial_font_pooling == 'gru' and (config.adversarial_font_level != 'line' or
            config.disentangled_font_mode not in {'adversarial', 'both'}):
        raise ValueError('GRU pooling requires an active line-level adversarial font head')
    disentangled = config.alignment_embedding == 'character'
    if disentangled:
        if config.font_adversarial or config.local_positive_dtw_weight:
            raise ValueError('Character projection uses separate font heads and no local DTW auxiliary')
        if (config.disentangled_font_mode in {'normal', 'both'}) != (config.normal_font_weight > 0):
            raise ValueError('Normal font-head mode and weight must agree')
        if (config.disentangled_font_mode in {'adversarial', 'both'}) != (config.adversarial_font_weight > 0):
            raise ValueError('Adversarial font-head mode and weight must agree')
        if config.disentangled_font_mode != 'disabled':
            names = config.font_domain_names.split(',')
            if len(names) < 2 or any(not n for n in names) or len(set(names)) != len(names):
                raise ValueError('Disentangled font heads require two distinct training domains')
    elif (config.disentangled_font_mode != 'disabled' or config.normal_font_weight
          or config.adversarial_font_weight):
        raise ValueError('Disentangled font heads require alignment_embedding=character')
    if config.font_adversarial:
        if config.font_feature_source == 'disabled' or (config.fusion_mode == 'none' and
                config.font_feature_source in {'fused', 'local_fused'}):
            raise ValueError('Selected font head is unavailable in the chosen architecture')
        if (config.font_feature_source in {'local', 'both'} and config.font_local_head_weight == 0
                and config.font_feature_source == 'local') or (config.font_feature_source in {'context', 'both'}
                and config.font_context_head_weight == 0 and config.font_feature_source == 'context'):
            raise ValueError('Enabled font head needs positive weight')
        if (config.font_feature_source == 'both' and
                config.font_local_head_weight == config.font_context_head_weight == 0):
            raise ValueError('At least one font head needs positive weight')
        names = config.font_domain_names.split(',')
        if len(names) < 2 or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError('Font adversarial training requires at least two unique training domains')
    if not config.enable_negative_samples and (config.negative_dtw_weight or
            config.negative_loss_type == 'hybrid_typed' and
            (config.strong_negative_weight or config.wrong_letter_weight or config.order_negative_weight)):
        raise ValueError('Negative weights are active while enable_negative_samples=False')
    if config.alignment_loss not in {'soft_dtw', 'soft_drop_dtw'}:
        raise ValueError('alignment_loss must be soft_dtw or soft_drop_dtw')
    if config.variable_width_images != config.preserve_aspect_ratio or config.variable_length_windows != config.variable_width_images:
        raise ValueError('Aspect-ratio preservation, variable widths and variable windows must be enabled together')
    if config.original_image_size and not config.variable_length_windows:
        raise ValueError('original_image_size requires variable-width images and windows')
    if config.alignment_loss == 'soft_drop_dtw' and (config.alignment_objective != 'dtw' or config.dtw_normalization != 'aligned_mean'):
        raise ValueError('soft_drop_dtw requires DTW and aligned_mean normalization')
    if config.alignment_loss == 'soft_drop_dtw' and not config.enable_padding_drop:
        raise ValueError('soft_drop_dtw requires explicit mandatory padding drops')
    if config.padding_drop_cost != 0 or not all(math.isfinite(x) and x >= 0 for x in (config.space_drop_cost, config.text_drop_cost)):
        raise ValueError('PAD cost must be zero and real-window drop costs finite and nonnegative')
    if config.text_drop_cost <= config.space_drop_cost:
        raise ValueError('text_drop_cost must exceed space_drop_cost')
    if config.space_detection_mode != 'foreground_ratio' or not 0 < config.space_foreground_threshold < 1:
        raise ValueError('Unsupported space detection mode or foreground threshold')
    if not 0 <= config.min_positive_text_coverage <= 1:
        raise ValueError('min_positive_text_coverage must be in [0,1]')
    if config.space_mode not in {'off', 'optional'}:
        raise ValueError('space_mode must be off or optional')
    if not math.isfinite(config.space_skip_penalty_ratio) or config.space_skip_penalty_ratio <= 0:
        raise ValueError('space_skip_penalty_ratio must be finite and positive')
    if config.space_mode == 'optional' and (config.alignment_objective != 'dtw'
                                            or config.dtw_cost_mode != 'full_alphabet_nll'
                                            or config.dtw_normalization != 'aligned_mean'):
        raise ValueError('Optional spaces require DTW, full_alphabet_nll and aligned_mean')
    if config.alignment_objective not in {'dtw', 'ctc'}:
        raise ValueError('alignment_objective must be dtw or ctc')
    if config.dtw_cost_mode not in {'full_alphabet_nll', 'cosine'}:
        raise ValueError('Unknown dtw_cost_mode')
    if config.dtw_normalization not in {'legacy', 'aligned_mean'}:
        raise ValueError('dtw_normalization must be legacy or aligned_mean')
    if config.negative_loss_type not in {'ranking', 'absolute', 'hybrid_typed'}:
        raise ValueError('negative_loss_type must be ranking, absolute or hybrid_typed')
    if not 1 <= config.hard_negative_k <= config.negative_count:
        raise ValueError('Require 1 <= hard_negative_k <= negative_count')
    if config.negative_target_mode not in {'fixed', 'uniform_ratio'}:
        raise ValueError('negative_target_mode must be fixed or uniform_ratio')
    if config.negative_loss_type == 'hybrid_typed':
        if config.negative_dtw_weight or config.ranking_aux_weight or config.wrong_letter_unlikelihood_weight:
            raise ValueError('hybrid_typed uses its own component weights; set legacy negative weights to zero')
        if sum((config.strong_negative_count, config.local_substitution_count,
                config.order_negative_count)) != config.negative_count:
            raise ValueError('Typed negative counts must sum to negative_count')
        if any(v < 0 for v in (config.strong_negative_count, config.local_substitution_count,
                               config.order_negative_count)):
            raise ValueError('Typed negative counts must be nonnegative')
        if (not all(math.isfinite(v) and v >= 0 for v in
                    (config.strong_negative_weight, config.wrong_letter_weight,
                     config.order_negative_weight, config.order_margin))):
            raise ValueError('Typed weights and order margin must be finite and nonnegative')
        if not .70 <= config.strong_negative_severity <= .90:
            raise ValueError('strong_negative_severity must be in [0.70, 0.90]')
        if not .20 <= config.local_substitution_severity <= .35:
            raise ValueError('local_substitution_severity must be in [0.20, 0.35]')
        if (config.alignment_objective != 'dtw' or config.dtw_cost_mode != 'full_alphabet_nll'
                or config.dtw_normalization != 'aligned_mean' or config.negative_target_mode != 'uniform_ratio'):
            raise ValueError('hybrid_typed requires aligned_mean full_alphabet_nll DTW and uniform_ratio targets')
        if config.negative_curriculum_epochs:
            raise ValueError('hybrid_typed requires negative_curriculum_epochs=0')
    if not math.isfinite(config.negative_softness) or config.negative_softness <= 0:
        raise ValueError('negative_softness must be finite and positive')
    if config.negative_target_mode == 'fixed':
        if (not all(math.isfinite(x) for x in (config.negative_target_min, config.negative_target_max))
                or not 0 < config.negative_target_min < config.negative_target_max):
            raise ValueError('Fixed targets require 0 < min < max')
    elif (not all(math.isfinite(x) for x in
                  (config.negative_target_min_ratio, config.negative_target_max_ratio))
          or not 0 < config.negative_target_min_ratio < config.negative_target_max_ratio <= 1.5):
        raise ValueError('Uniform-ratio targets require 0 < min_ratio < max_ratio <= 1.5')
    if any(not math.isfinite(x) or x < 0 for x in
           (config.ranking_aux_weight, config.wrong_letter_unlikelihood_weight)):
        raise ValueError('Auxiliary weights must be finite and nonnegative')
    if config.negative_dtw_weight == 0 and (config.ranking_aux_weight or config.wrong_letter_unlikelihood_weight):
        raise ValueError('Negative auxiliaries require negative_dtw_weight > 0')
    if config.negative_loss_type == 'absolute' and (config.alignment_objective != 'dtw'
                                                   or config.dtw_cost_mode != 'full_alphabet_nll'
                                                   or config.dtw_normalization != 'aligned_mean'):
        raise ValueError('Absolute negative loss requires DTW, full_alphabet_nll and aligned_mean normalization')
    if config.negative_loss_type == 'ranking' and (config.ranking_aux_weight or config.wrong_letter_unlikelihood_weight):
        raise ValueError('Auxiliary ranking/wrong-letter weights require absolute negative loss')
    if config.wrong_letter_unlikelihood_weight and (config.negative_loss_type != 'absolute'
                                                   or config.alignment_objective != 'dtw'):
        raise ValueError('Wrong-letter unlikelihood requires absolute DTW negative loss')
    if any(not math.isfinite(v) or v < 0 for v in (config.negative_dtw_weight, config.negative_margin, config.position_prior)):
        raise ValueError('Negative weight, margin and position prior must be finite and nonnegative')
    if not math.isfinite(config.competition_temperature) or config.competition_temperature <= 0:
        raise ValueError('competition_temperature must be positive')
    if not math.isfinite(config.ctc_blank_logit):
        raise ValueError('ctc_blank_logit must be finite')
    if config.alphabet_inventory:
        from text_embedding import clean_letters
        if ''.join(clean_letters(config.alphabet_inventory)) != config.alphabet_inventory or len(set(config.alphabet_inventory)) != len(config.alphabet_inventory):
            raise ValueError('alphabet_inventory must be unique normalized Arabic letters')
    if config.negative_count < 1 or not 0 < config.negative_severity <= 1:
        raise ValueError('negative_count >= 1 and negative_severity in (0,1] required')
    if min(config.negative_warmup_epochs, config.negative_curriculum_epochs) < 0:
        raise ValueError('Negative warmup/curriculum epochs must be nonnegative')
    operations = set(config.negative_operations.split(','))
    if not operations or not operations <= {'substitute', 'adjacent', 'blocks', 'words', 'shift', 'shuffle'}:
        raise ValueError('Unknown/empty negative_operations')
    if config.alignment_objective == 'ctc' and (config.position_prior != 0 or config.dtw_cost_mode != 'full_alphabet_nll'):
        raise ValueError('CTC requires full_alphabet_nll and --position-prior 0 (no DTW prior)')


def negatives_enabled(config):
    if not config.enable_negative_samples:
        return False
    if config.negative_loss_type == 'hybrid_typed':
        return bool(config.strong_negative_weight or config.wrong_letter_weight or config.order_negative_weight)
    return bool(config.negative_dtw_weight)
