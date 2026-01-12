"""
Model factory for creating models from configuration.
"""

from omegaconf import DictConfig
from typing import Optional
import logging

from .architectures import CNNOnly, CNNTransformer, MultiModalEMGNet, BaseEMGModel

logger = logging.getLogger(__name__)


def build_model(
    config: DictConfig,
    n_channels: Optional[int] = None,
    n_classes: Optional[int] = None,
    input_length: Optional[int] = None
) -> BaseEMGModel:
    """
    Build a model from configuration.
    
    Args:
        config: Model configuration (config.model from Hydra)
        n_channels: Number of input channels (overrides config if provided)
        n_classes: Number of classes (overrides config if provided)
        input_length: Input sequence length (overrides config if provided)
        
    Returns:
        Initialized model
    """
    # Get model parameters
    n_channels = n_channels or config.n_channels
    n_classes = n_classes or config.n_classes
    input_length = input_length or config.get('input_length', 1000)
    
    model_name = config.name
    
    logger.info(f"Building model: {model_name}")
    logger.info(f"  n_channels: {n_channels}")
    logger.info(f"  n_classes: {n_classes}")
    logger.info(f"  input_length: {input_length}")
    
    # Build model based on type
    if model_name == "baseline_cnn":
        model = CNNOnly(
            n_channels=n_channels,
            n_classes=n_classes,
            cnn_channels=config.cnn.channels,
            cnn_kernel_sizes=config.cnn.kernel_sizes,
            cnn_pooling_sizes=config.cnn.pooling_sizes,
            dropout=config.cnn.dropout,
            activation=config.cnn.get('activation', 'relu'),
            classifier_hidden_dims=config.classifier.get('hidden_dims', None),
            pooling_type=config.get('pooling_type', 'avg')
        )
        
    elif model_name == "cnn_transformer":
        model = CNNTransformer(
            n_channels=n_channels,
            n_classes=n_classes,
            # CNN params
            cnn_channels=config.cnn.channels,
            cnn_kernel_sizes=config.cnn.kernel_sizes,
            cnn_pooling_sizes=config.cnn.pooling_sizes,
            cnn_dropout=config.cnn.dropout,
            cnn_activation=config.cnn.get('activation', 'relu'),
            # Transformer params
            transformer_d_model=config.transformer.d_model,
            transformer_nhead=config.transformer.nhead,
            transformer_num_layers=config.transformer.num_layers,
            transformer_dim_feedforward=config.transformer.dim_feedforward,
            transformer_dropout=config.transformer.dropout,
            transformer_activation=config.transformer.activation,
            use_cls_token=config.transformer.use_cls_token,
            positional_encoding_type=config.positional_encoding.type,
            # Classifier params
            classifier_hidden_dims=config.classifier.get('hidden_dims', None),
            classifier_dropout=config.classifier.dropout,
            classifier_pooling=config.classifier.get('pooling', 'cls')
        )
        
    elif model_name == "multimodal_full":
        model = MultiModalEMGNet(
            n_channels=n_channels,
            n_classes=n_classes,
            input_length=input_length,
            # Feature flags
            use_frequency_branch=config.use_frequency_branch,
            use_spatial_attention=config.use_spatial_attention,
            use_multiscale=config.use_multiscale,
            use_transformer=config.use_transformer,
            # Time-domain CNN
            cnn_channels=config.cnn.channels,
            cnn_kernel_sizes=config.cnn.kernel_sizes,
            cnn_pooling_sizes=config.cnn.pooling_sizes,
            cnn_dropout=config.cnn.dropout,
            # Multi-scale params
            multiscale_type=config.multiscale.type if config.use_multiscale else 'inception',
            multiscale_kernel_sizes=config.multiscale.kernel_sizes if config.use_multiscale else [3, 7, 11],
            multiscale_location=config.multiscale.location if config.use_multiscale else 'first_block',
            # Spatial attention params
            spatial_attention_reduction=config.spatial_attention.reduction_ratio if config.use_spatial_attention else 16,
            spatial_attention_location=config.spatial_attention.location if config.use_spatial_attention else 'all',
            # Frequency params
            freq_stft_n_fft=config.frequency.n_fft if config.use_frequency_branch else 128,
            freq_stft_hop_length=config.frequency.hop_length if config.use_frequency_branch else 32,
            freq_cnn_channels=config.frequency.channels if config.use_frequency_branch else [64, 128, 256],
            # Fusion
            fusion_type=config.fusion.type if config.use_frequency_branch else 'concatenate',
            # Transformer
            transformer_d_model=config.transformer.d_model if config.use_transformer else 256,
            transformer_nhead=config.transformer.nhead if config.use_transformer else 8,
            transformer_num_layers=config.transformer.num_layers if config.use_transformer else 4,
            transformer_dim_feedforward=config.transformer.dim_feedforward if config.use_transformer else 1024,
            transformer_dropout=config.transformer.dropout if config.use_transformer else 0.1,
            use_cls_token=config.transformer.use_cls_token if config.use_transformer else True,
            # Classifier
            classifier_hidden_dims=config.classifier.get('hidden_dims', None),
            classifier_dropout=config.classifier.dropout
        )
        
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    # Log model info
    model_info = model.get_model_info()
    logger.info(f"Model created:")
    logger.info(f"  Total parameters: {model_info['total_parameters']:,}")
    logger.info(f"  Trainable parameters: {model_info['trainable_parameters']:,}")
    
    if 'novel_techniques' in model_info:
        logger.info(f"  Novel techniques:")
        for technique, enabled in model_info['novel_techniques'].items():
            logger.info(f"    {technique}: {enabled}")
    
    return model