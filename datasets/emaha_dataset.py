"""
EMAHA dataset family (DB1, DB4, DB5, DB7).
Wrapper around EMGDataset with EMAHA-specific utilities.
"""

from pathlib import Path
from typing import Dict, Optional, List
import logging

from .emg_dataset import EMGDataset

logger = logging.getLogger(__name__)


class EMAHADataset(EMGDataset):
    """
    EMAHA dataset family wrapper.
    
    Provides EMAHA-specific functionality like activity descriptions,
    channel names, etc.
    """
    
    # Activity descriptions for EMAHA-DB1
    EMAHA_DB1_ACTIVITIES = {
        0: "A0_Rest",
        1: "A1_Tossing_Coin",
        2: "A2_Finger_Snapping",
        3: "A3_Pull_Drawer_Empty_Post",
        4: "A4_Pull_Drawer_Weight_Post",
        5: "A5_Pull_Drawer_Empty_Ant",
        6: "A6_Pull_Drawer_Weight_Ant",
        7: "A7_Push_Drawer_Empty_Post",
        8: "A8_Push_Drawer_Weight_Post",
        9: "A9_Clasping_Hands",
        10: "A10_Hand_Clapping",
        11: "A11_Grasp_Water_Bottle",
        12: "A12_Grasp_Hammer",
        13: "A13_Grasp_Saw",
        14: "A14_Writing_Pen",
        15: "A15_Writing_Marker",
        16: "A16_Lift_Bucket",
        17: "A17_Typing_Keyboard",
        18: "A18_Drinking_Cup",
        19: "A19_Phone_Call",
        20: "A20_Grasp_Book",
    }
    
    # Channel descriptions (common across EMAHA datasets)
    CHANNEL_DESCRIPTIONS = {
        0: "Chan_1_BR_Brachio_Radialis",
        1: "Chan_2_FCR_Flexor_Carpi_Radialis",
        2: "Chan_3_FCU_Flexor_Carpi_Ulnaris",
        3: "Chan_4_BB_Biceps_Brachii",
        4: "Chan_5_APB_Abductor_Pollicis_Brevis",
    }
    
    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        db_name: str = "DB1",
        class_names: Optional[List[str]] = None,
        channel_names: Optional[List[str]] = None,
        augmentation_config: Optional[Dict] = None,
        load_on_init: bool = True
    ):
        """
        Initialize EMAHA dataset.
        
        Args:
            data_root: Path to processed data directory
            split: Dataset split ('train' or 'test')
            db_name: Database name (DB1, DB4, DB5, DB7)
            class_names: Optional list of class names
            channel_names: Optional list of channel names
            augmentation_config: Configuration for data augmentation
            load_on_init: Whether to load data immediately
        """
        self.db_name = db_name
        dataset_name = f"EMAHA-{db_name}"
        
        # Use provided names or defaults
        self.class_names = class_names
        self.channel_names = channel_names
        
        # For DB1, use predefined activity names if not provided
        if db_name == "DB1" and class_names is None:
            self.class_names = [
                self.EMAHA_DB1_ACTIVITIES.get(i, f"Activity_{i}")
                for i in range(21)
            ]
        
        if channel_names is None:
            self.channel_names = [
                self.CHANNEL_DESCRIPTIONS.get(i, f"Channel_{i}")
                for i in range(5)
            ]
        
        # Initialize parent class
        super().__init__(
            data_root=data_root,
            split=split,
            dataset_name=dataset_name,
            n_channels=5,  # EMAHA datasets have 5 channels
            n_classes=21 if db_name == "DB1" else 10,  # Update when DB4/5/7 specs are known
            augmentation_config=augmentation_config,
            load_on_init=load_on_init
        )
    
    def get_activity_name(self, label: int) -> str:
        """
        Get human-readable activity name for a label.
        
        Args:
            label: Activity label (0-20 for DB1)
            
        Returns:
            Activity name string
        """
        if self.class_names is not None and label < len(self.class_names):
            return self.class_names[label]
        return f"Activity_{label}"
    
    def get_channel_name(self, channel_idx: int) -> str:
        """
        Get human-readable channel name.
        
        Args:
            channel_idx: Channel index (0-4)
            
        Returns:
            Channel name string
        """
        if self.channel_names is not None and channel_idx < len(self.channel_names):
            return self.channel_names[channel_idx]
        return f"Channel_{channel_idx}"
    
    def get_dataset_info(self) -> Dict:
        """
        Get dataset information with EMAHA-specific details.
        
        Returns:
            Dictionary with dataset metadata
        """
        info = super().get_dataset_info()
        info.update({
            'database': self.db_name,
            'class_names': self.class_names,
            'channel_names': self.channel_names,
        })
        return info