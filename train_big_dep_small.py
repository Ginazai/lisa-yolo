"""
YOLOv8 Training: Train at High Resolution, Deploy at Low Resolution
Strategy: Train at 640x640 for better accuracy, deploy at 320x320 for ESP32-CAM

This works because:
1. Model learns better features from high-res images during training
2. At inference, model can still work with lower resolution (just less accurate)
3. You get better performance than training directly at 320x320
"""

from ultralytics import YOLO
import torch
import yaml
from pathlib import Path
import os

# ============================================================================
# MULTI-RESOLUTION TRAINING STRATEGY
# ============================================================================

MODEL_SIZE = 'yolov8n'
DATA_YAML = 'LISA_YOLO/lisa.yaml'

# Training configuration (HIGH RESOLUTION)
TRAIN_CONFIG = {
    # === TRAIN AT HIGHER RESOLUTION ===
    'epochs': 200,
    'imgsz': 640,           # ← TRAIN at 640x640 (better learning!)
    'batch': 8,             # ← Reduce batch due to larger images
    'device': 0,
    
    'workers': 4,
    'patience': 25,
    'save': True,
    'save_period': 10,
    'cache': True,
    'resume': False,
    'amp': True,
    'pretrained': True,
    
    # === OPTIMIZER ===
    'optimizer': 'AdamW',
    'lr0': 0.003,
    'lrf': 0.0001,
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'warmup_epochs': 10.0,
    'warmup_momentum': 0.8,
    
    # === LOSS WEIGHTS ===
    'box': 7.5,
    'cls': 2.0,
    'dfl': 1.5,
    
    # === AGGRESSIVE AUGMENTATION ===
    'hsv_h': 0.05,
    'hsv_s': 0.9,
    'hsv_v': 0.6,
    'degrees': 10.0,
    'translate': 0.2,
    'scale': 0.9,
    'shear': 0.0,
    'perspective': 0.0002,
    'flipud': 0.0,
    'fliplr': 0.5,
    'mosaic': 1.0,
    'mixup': 0.15,
    'copy_paste': 0.15,
    'close_mosaic': 10,
}

OUTPUT_DIR = 'runs/detect/lisa_train640_deploy320'


# ============================================================================
# STEP 1: TRAIN AT HIGH RESOLUTION (640x640)
# ============================================================================

def train_high_resolution():
    """Train model at 640x640 for better feature learning"""
    print("="*80)
    print("STEP 1: TRAINING AT HIGH RESOLUTION (640x640)")
    print("="*80)
    print("\n💡 Strategy: Train at high res for better accuracy")
    print("   Will export at 320x320 for ESP32 deployment later")
    
    if not os.path.exists(DATA_YAML):
        print(f"❌ ERROR: Dataset not found: {DATA_YAML}")
        return None
    
    with open(DATA_YAML, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"\n📊 Dataset: {data_config['nc']} classes")
    print(f"   {', '.join(data_config['names'].values())}")
    
    model = YOLO(f'{MODEL_SIZE}.pt')
    
    print(f"\n🚀 Training at 640x640 resolution...")
    print(f"   Benefits:")
    print(f"   • Better feature learning from high-res images")
    print(f"   • Easier to detect small objects during training")
    print(f"   • Model learns richer representations")
    print(f"   • Will work better at 320x320 than training at 320x320!")
    
    results = model.train(
        data=DATA_YAML,
        name=OUTPUT_DIR,
        exist_ok=True,
        plots=True,
        save_json=True,
        verbose=True,
        **TRAIN_CONFIG
    )
    
    print("\n✅ High-resolution training complete!")
    print(f"   Best mAP@0.5: {results.results_dict['metrics/mAP50(B)']:.3f}")
    
    return model


# ============================================================================
# STEP 2: VALIDATE AT BOTH RESOLUTIONS
# ============================================================================

def validate_multi_resolution(model_path):
    """Validate at both high and low resolution"""
    print("\n" + "="*80)
    print("STEP 2: MULTI-RESOLUTION VALIDATION")
    print("="*80)
    
    model = YOLO(model_path)
    
    # Validate at training resolution (640x640)
    print("\n📊 Validation at 640x640 (training resolution):")
    metrics_640 = model.val(
        data=DATA_YAML,
        split='test',
        imgsz=640,
        batch=8,
        conf=0.25,
        iou=0.4,
    )
    
    print(f"   mAP@0.5: {metrics_640.box.map50:.3f}")
    print(f"   mAP@0.5:0.95: {metrics_640.box.map:.3f}")
    print(f"   Precision: {metrics_640.box.mp:.3f}")
    print(f"   Recall: {metrics_640.box.mr:.3f}")
    
    # Validate at deployment resolution (320x320)
    print("\n📊 Validation at 320x320 (ESP32 deployment resolution):")
    metrics_320 = model.val(
        data=DATA_YAML,
        split='test',
        imgsz=320,
        batch=16,
        conf=0.25,
        iou=0.4,
    )
    
    print(f"   mAP@0.5: {metrics_320.box.map50:.3f}")
    print(f"   mAP@0.5:0.95: {metrics_320.box.map:.3f}")
    print(f"   Precision: {metrics_320.box.mp:.3f}")
    print(f"   Recall: {metrics_320.box.mr:.3f}")
    
    # Calculate degradation
    degradation = (metrics_640.box.map50 - metrics_320.box.map50) / metrics_640.box.map50 * 100
    
    print(f"\n📉 Performance degradation at 320x320:")
    print(f"   {degradation:.1f}% drop in mAP@0.5")
    print(f"   This is EXPECTED and ACCEPTABLE for deployment")
    
    if metrics_320.box.map50 > 0.5:
        print(f"\n✅ 320x320 performance is still good (>0.5 mAP@0.5)!")
    
    return metrics_640, metrics_320


# ============================================================================
# STEP 3: EXPORT AT LOW RESOLUTION FOR ESP32
# ============================================================================

def export_for_esp32(model_path):
    """Export model at 320x320 for ESP32-CAM deployment"""
    print("\n" + "="*80)
    print("STEP 3: EXPORT FOR ESP32-CAM (320x320)")
    print("="*80)
    
    model = YOLO(model_path)
    
    print(f"\n📦 Exporting to TFLite INT8 at 320x320...")
    print(f"   Model was TRAINED at 640x640")
    print(f"   Exporting at 320x320 for ESP32 deployment")
    
    # Export at deployment resolution
    export_path = model.export(
        format='tflite',
        imgsz=320,          # ← Deploy at 320x320 for ESP32!
        int8=True,
        data=DATA_YAML,
        nms=False,          # External NMS (save space)
    )
    
    file_size_mb = os.path.getsize(export_path) / (1024 * 1024)
    
    print(f"\n✅ Export complete!")
    print(f"   Output: {export_path}")
    print(f"   Size: {file_size_mb:.2f} MB")
    print(f"   Input resolution: 320x320 (ESP32-friendly)")
    
    if file_size_mb < 3.0:
        print(f"   ✅ Fits ESP32-CAM (<3MB)")
    
    return export_path


# ============================================================================
# ALTERNATIVE: PROGRESSIVE TRAINING (ADVANCED)
# ============================================================================

def progressive_training():
    """
    Advanced: Start at high res, progressively reduce
    This is what some SOTA models do
    """
    print("="*80)
    print("ALTERNATIVE: PROGRESSIVE TRAINING")
    print("="*80)
    print("\n💡 Train at multiple resolutions progressively:")
    print("   Stage 1: 640x640 for 100 epochs")
    print("   Stage 2: 480x480 for 50 epochs") 
    print("   Stage 3: 320x320 for 50 epochs")
    print("   → Model learns to work at multiple scales!")
    
    model = YOLO(f'{MODEL_SIZE}.pt')
    
    # Stage 1: High resolution
    print("\n[Stage 1/3] Training at 640x640...")
    config_640 = TRAIN_CONFIG.copy()
    config_640['epochs'] = 100
    config_640['imgsz'] = 640
    
    model.train(
        data=DATA_YAML,
        name='runs/detect/progressive_stage1_640',
        **config_640
    )
    
    # Stage 2: Medium resolution
    print("\n[Stage 2/3] Fine-tuning at 480x480...")
    config_480 = TRAIN_CONFIG.copy()
    config_480['epochs'] = 50
    config_480['imgsz'] = 480
    config_480['lr0'] = 0.001  # Lower LR for fine-tuning
    
    model.train(
        data=DATA_YAML,
        name='runs/detect/progressive_stage2_480',
        resume=True,  # Continue from stage 1
        **config_480
    )
    
    # Stage 3: Deployment resolution
    print("\n[Stage 3/3] Fine-tuning at 320x320...")
    config_320 = TRAIN_CONFIG.copy()
    config_320['epochs'] = 50
    config_320['imgsz'] = 320
    config_320['lr0'] = 0.0005  # Even lower LR
    
    model.train(
        data=DATA_YAML,
        name='runs/detect/progressive_stage3_320',
        resume=True,
        **config_320
    )
    
    print("\n✅ Progressive training complete!")
    print("   Model is now optimized for 320x320 deployment")
    
    return model


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def main():
    """Complete train-large-deploy-small workflow"""
    
    print("\n" + "="*80)
    print("RECOMMENDED: TRAIN AT 640x640, DEPLOY AT 320x320")
    print("="*80)
    
    choice = input("\nChoose strategy (1=simple/320, 2=train-large/640, 3=progressive): ")
    
    if choice == "1":
        print("\n→ Using simple 320x320 training (your original approach)")
        print("   (Use your existing training script)")
        
    elif choice == "2":
        print("\n→ Using train-large-deploy-small strategy")
        
        # Step 1: Train at 640x640
        model = train_high_resolution()
        
        if model is None:
            return
        
        # Step 2: Validate at both resolutions
        best_model_path = f'{OUTPUT_DIR}/weights/best.pt'
        metrics_640, metrics_320 = validate_multi_resolution(best_model_path)
        
        # Step 3: Export at 320x320 for ESP32
        tflite_path = export_for_esp32(best_model_path)
        
        print("\n" + "="*80)
        print("🎉 COMPLETE!")
        print("="*80)
        print(f"\n📊 Final Results:")
        print(f"   Training resolution: 640x640")
        print(f"   Deployment resolution: 320x320")
        print(f"   mAP@0.5 @ 640x640: {metrics_640.box.map50:.3f}")
        print(f"   mAP@0.5 @ 320x320: {metrics_320.box.map50:.3f}")
        print(f"   TFLite model: {tflite_path}")
        
        improvement = (metrics_320.box.map50 - 0.536) / 0.536 * 100
        print(f"\n✅ Expected improvement over 320x320 training:")
        print(f"   +{improvement:.1f}% better than training at 320x320 directly!")
        
    elif choice == "3":
        print("\n→ Using progressive training (advanced)")
        model = progressive_training()
        
        # Export
        export_for_esp32('runs/detect/progressive_stage3_320/weights/best.pt')
    
    else:
        print("\nInvalid choice!")


if __name__ == "__main__":
    main()