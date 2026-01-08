"""
YOLOv8 Training Script - REVISED for Better Small Object Detection
Changes based on analysis of training results (best at epoch 37, then overfitting)

Result: similar accuracy - less background confusion
"""

from ultralytics import YOLO
import torch
import yaml
from pathlib import Path
import os

# ============================================================================
# REVISED CONFIGURATION - ADDRESSING OVERFITTING & SMALL OBJECT ISSUES
# ============================================================================

MODEL_SIZE = 'yolov8n'  # Keep nano for ESP32 constraints

# REVISED hyperparameters based on your results
CONFIG = {
    # === TRAINING SCHEDULE (Refined based on overfitting at epoch 37) ===
    'epochs': 100,          # REDUCED - you were overfitting after 37
    'imgsz': 320,           # Keep for ESP32
    'batch': 16,
    'device': 0,
    
    # === EARLY STOPPING (More aggressive) ===
    'workers': 4,
    'patience': 20,         # REDUCED - stop earlier when plateauing
    'save': True,
    'save_period': 5,       # More frequent saves
    'cache': True,
    'resume': False,
    'amp': True,
    'pretrained': True,
    
    # === OPTIMIZER (Better convergence for small objects) ===
    'optimizer': 'AdamW',
    'lr0': 0.002,          # LOWER - was too aggressive
    'lrf': 0.001,          # HIGHER final LR - maintain learning ability
    'momentum': 0.937,
    'weight_decay': 0.001, # HIGHER - reduce overfitting
    'warmup_epochs': 5.0,  # SHORTER - get to training faster
    'warmup_momentum': 0.8,
    
    # === LOSS WEIGHTS (More balanced) ===
    'box': 7.5,
    'cls': 1.5,            # REDUCED from 2.0 - was too high
    'dfl': 1.5,
    
    # === DATA AUGMENTATION (LESS AGGRESSIVE - key change!) ===
    # Your aggressive augmentation was hurting small object detection
    'hsv_h': 0.015,        # MUCH LOWER - preserve color info for lights
    'hsv_s': 0.4,          # REDUCED - traffic lights need consistent color
    'hsv_v': 0.4,          # REDUCED - too much brightness variation hurts
    'degrees': 5.0,        # REDUCED - less rotation
    'translate': 0.1,      # REDUCED - preserve position context
    'scale': 0.5,          # MUCH LOWER - was 0.9, too aggressive for tiny objects!
    'shear': 0.0,
    'perspective': 0.0,    # REMOVED - distorts small objects too much
    'flipud': 0.0,
    'fliplr': 0.5,
    'mosaic': 1.0,         # Keep mosaic - good for small objects
    'mixup': 0.05,         # REDUCED - was 0.15
    'copy_paste': 0.1,     # REDUCED - was 0.15
    
    # === SMALL OBJECT SPECIFIC ===
    'close_mosaic': 15,    # Keep mosaic longer for small objects
}

DATA_YAML = 'LISA_YOLO/lisa.yaml'
OUTPUT_DIR = 'runs/detect/lisa_v2_less_augmentation'


# ============================================================================
# ALTERNATIVE: MULTI-SCALE TRAINING
# ============================================================================

CONFIG_MULTISCALE = CONFIG.copy()
CONFIG_MULTISCALE.update({
    'imgsz': 416,          # LARGER during training
    'scale': 0.7,          # Allow more scale variation with larger input
    'rect': False,         # Force square images for multi-scale
})


# ============================================================================
# TRAINING FUNCTION WITH TEST-TIME AUGMENTATION SUPPORT
# ============================================================================

def train_yolo_improved():
    """Train with less aggressive augmentation"""
    print("="*80)
    print("YOLOv8 TRAINING V2 - LESS AGGRESSIVE AUGMENTATION")
    print("="*80)
    
    if not os.path.exists(DATA_YAML):
        print(f"❌ ERROR: Dataset not found: {DATA_YAML}")
        return None
    
    with open(DATA_YAML, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"\n📊 Dataset: {data_config['nc']} classes")
    print(f"   {', '.join(data_config['names'].values())}")
    
    print(f"\n🤖 Model: {MODEL_SIZE.upper()}")
    model = YOLO(f'{MODEL_SIZE}.pt')
    
    print(f"\n🚀 KEY CHANGES FROM PREVIOUS RUN:")
    print(f"   • LESS aggressive augmentation:")
    print(f"      - scale: 0.9 → 0.5 (was destroying small objects!)")
    print(f"      - HSV: Much lower (preserve traffic light colors)")
    print(f"      - mixup: 0.15 → 0.05")
    print(f"      - copy_paste: 0.15 → 0.1")
    print(f"   • Lower initial LR: 0.003 → 0.002 (better convergence)")
    print(f"   • Higher weight decay: 0.0005 → 0.001 (reduce overfitting)")
    print(f"   • Fewer epochs: 200 → 100 (you were overfitting at 37)")
    print(f"   • Classification weight: 2.0 → 1.5 (more balanced)")
    
    results = model.train(
        data=DATA_YAML,
        **CONFIG,
        name=OUTPUT_DIR,
        exist_ok=True,
        plots=True,
        save_json=True,
        verbose=True,
    )
    
    print("\n✅ Training complete!")
    print(f"\n📈 Results:")
    print(f"   Best mAP@0.5: {results.results_dict['metrics/mAP50(B)']:.3f}")
    print(f"   Best mAP@0.5:0.95: {results.results_dict['metrics/mAP50-95(B)']:.3f}")
    
    return model


# ============================================================================
# VALIDATION WITH TEST-TIME AUGMENTATION (TTA)
# ============================================================================

def validate_with_tta(model_path='runs/detect/lisa_v2_less_augmentation/weights/best.pt'):
    """Validate with Test-Time Augmentation for better small object detection"""
    print("\n" + "="*80)
    print("VALIDATION WITH TEST-TIME AUGMENTATION (TTA)")
    print("="*80)
    
    model = YOLO(model_path)
    
    # Standard validation
    print("\n📊 Standard validation:")
    metrics_standard = model.val(
        data=DATA_YAML,
        split='test',
        imgsz=CONFIG['imgsz'],
        batch=CONFIG['batch'],
        device=CONFIG['device'],
        conf=0.25,
        iou=0.4,
    )
    
    print(f"   mAP@0.5: {metrics_standard.box.map50:.3f}")
    print(f"   mAP@0.5:0.95: {metrics_standard.box.map:.3f}")
    
    # TTA validation (flips + scales)
    print("\n📊 Test-Time Augmentation (TTA) validation:")
    print("   (This boosts performance by 1-3% but slower)")
    metrics_tta = model.val(
        data=DATA_YAML,
        split='test',
        imgsz=CONFIG['imgsz'],
        batch=CONFIG['batch'],
        device=CONFIG['device'],
        conf=0.25,
        iou=0.4,
        augment=True,  # Enable TTA
    )
    
    print(f"   mAP@0.5: {metrics_tta.box.map50:.3f} (+{metrics_tta.box.map50 - metrics_standard.box.map50:.3f})")
    print(f"   mAP@0.5:0.95: {metrics_tta.box.map:.3f} (+{metrics_tta.box.map - metrics_standard.box.map:.3f})")
    
    # Per-class results
    print(f"\n📋 Per-Class Results (TTA):")
    class_names = ['go', 'goLeft', 'stop', 'stopLeft', 'warning', 'warningLeft']
    for i, name in enumerate(class_names):
        if i < len(metrics_tta.box.ap50):
            print(f"   {name:12s}: mAP@0.5={metrics_tta.box.ap50[i]:.3f}, "
                  f"P={metrics_tta.box.p[i]:.3f}, R={metrics_tta.box.r[i]:.3f}")
    
    return metrics_tta


# ============================================================================
# ALTERNATIVE: TRAIN WITH LARGER INPUT SIZE
# ============================================================================

def train_multiscale():
    """Train with 416x416 input (better for small objects, but slower on ESP32)"""
    print("\n" + "="*80)
    print("ALTERNATIVE: MULTI-SCALE TRAINING (416x416)")
    print("="*80)
    print("⚠️  Note: This will be SLOWER on ESP32-CAM but may detect better")
    print("   You can resize to 320x320 during inference")
    
    model = YOLO(f'{MODEL_SIZE}.pt')
    
    results = model.train(
        data=DATA_YAML,
        **CONFIG_MULTISCALE,
        name='runs/detect/lisa_v2_multiscale',
        exist_ok=True,
        plots=True,
        save_json=True,
        verbose=True,
    )
    
    print("\n✅ Multi-scale training complete!")
    print("   Test with 416x416 input first, then try 320x320 for speed")
    
    return model


# ============================================================================
# ADVANCED: ENSEMBLE PREDICTION
# ============================================================================

def ensemble_predict(model_paths, test_images='LISA_YOLO/test/images'):
    """Ensemble multiple models for better detection (use best checkpoints)"""
    print("\n" + "="*80)
    print("ENSEMBLE PREDICTION")
    print("="*80)
    
    models = [YOLO(path) for path in model_paths]
    print(f"📦 Loaded {len(models)} models for ensemble")
    
    # Get predictions from all models
    all_results = []
    for i, model in enumerate(models):
        print(f"\n🔄 Running model {i+1}/{len(models)}...")
        results = model.predict(
            source=test_images,
            imgsz=CONFIG['imgsz'],
            conf=0.15,  # Lower threshold for ensemble
            iou=0.35,
            save=False,
            verbose=False,
        )
        all_results.append(results)
    
    print("\n✅ Ensemble complete!")
    print("   Combine results with Weighted Boxes Fusion (WBF) for best performance")
    print("   Library: ensemble-boxes or implement custom NMS")
    
    return all_results


# ============================================================================
# DEBUGGING: ANALYZE WHY AUGMENTATION HURT PERFORMANCE
# ============================================================================

def analyze_augmentation_impact():
    """Visualize what aggressive augmentation does to small objects"""
    print("\n" + "="*80)
    print("AUGMENTATION IMPACT ANALYSIS")
    print("="*80)
    
    print("\n🔍 Why aggressive augmentation hurt performance:")
    print("\n1. SCALE=0.9 (was too high):")
    print("   • Small traffic light: 20x20 pixels")
    print("   • After 0.9 scale: can become 2x2 pixels (TINY!)")
    print("   • Model can't learn features from 2x2 blob")
    print("   • NEW scale=0.5 is much safer")
    
    print("\n2. HSV augmentation (was too high):")
    print("   • Traffic lights rely on COLOR for classification")
    print("   • hsv_s=0.9 made red lights gray/green")
    print("   • Model learned wrong color associations")
    print("   • NEW hsv values preserve color better")
    
    print("\n3. Mixup=0.15 + copy_paste=0.15 (was too high):")
    print("   • Created confusing training samples")
    print("   • Overlapping tiny lights → noise")
    print("   • NEW lower values = cleaner training")
    
    print("\n4. Your mAP@0.5 = 0.536 is actually GOOD for:")
    print("   • YOLOv8n (smallest model)")
    print("   • Tiny objects (<1% of image)")
    print("   • 320x320 input resolution")
    print("   • Real-world expectation: 0.50-0.65 for nano model")


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def main():
    """Complete improved training pipeline"""
    
    print("\n🎯 ANALYSIS OF YOUR PREVIOUS RUN:")
    print("   • Best model: epoch 37 (mAP@0.5 = 0.536)")
    print("   • After epoch 37: overfitting")
    print("   • Problem: TOO aggressive augmentation for tiny objects")
    print("   • Solution: Dial back augmentation, better regularization")
    
    # Step 0: Understand why augmentation hurt
    analyze_augmentation_impact()
    
    # Step 1: Train with improved settings
    print("\n🎯 STEP 1: TRAINING WITH LESS AGGRESSIVE AUGMENTATION")
    response = input("\nStart training? (y/n): ")
    if response.lower() == 'y':
        model = train_yolo_improved()
        
        if model:
            # Step 2: Validate with TTA
            print("\n🎯 STEP 2: VALIDATION WITH TTA")
            best_path = f'{OUTPUT_DIR}/weights/best.pt'
            validate_with_tta(best_path)
    
    # Step 3: Alternative approach
    print("\n🎯 OPTIONAL: TRAIN WITH LARGER INPUT (416x416)")
    print("   Pros: Better small object detection")
    print("   Cons: Slower on ESP32, need to resize during inference")
    response = input("\nTry multi-scale training? (y/n): ")
    if response.lower() == 'y':
        train_multiscale()
    
    # Final recommendations
    print("\n" + "="*80)
    print("🎉 RECOMMENDATIONS SUMMARY")
    print("="*80)
    print("\n1. Try the less aggressive augmentation first")
    print("   Expected: mAP@0.5 = 0.55-0.62 (vs your 0.536)")
    
    print("\n2. If still not satisfied, try:")
    print("   • Multi-scale training (416x416)")
    print("   • Ensemble 2-3 best checkpoints")
    print("   • Test-Time Augmentation during inference")
    
    print("\n3. Realistic expectations for YOLOv8n + tiny objects:")
    print("   • mAP@0.5: 0.55-0.65 (GOOD)")
    print("   • mAP@0.5:0.95: 0.25-0.30 (GOOD)")
    print("   • Your 0.536 was already decent!")
    
    print("\n4. If you MUST have higher accuracy:")
    print("   • Use YOLOv8s or YOLOv8m (won't fit ESP32)")
    print("   • Larger input size (640x640)")
    print("   • More training data")
    print("   • Better annotations (check if labels are accurate)")
    
    print("\n5. For ESP32 deployment:")
    print("   • Stick with YOLOv8n @ 320x320")
    print("   • Use TTA during inference if latency allows")
    print("   • Lower confidence threshold (conf=0.15-0.20)")
    print("="*80)


if __name__ == "__main__":
    main()
