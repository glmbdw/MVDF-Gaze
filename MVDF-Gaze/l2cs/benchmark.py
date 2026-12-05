import torch
import torch.nn as nn
import time
import sys
import traceback
from torchvision import models

print(">>> [1/5] Starting benchmark, checking dependencies...")

try:
    from thop import profile
    print("    thop library loaded.")
except ImportError:
    print("    ❌ Error: thop is not installed. Run: pip install thop")
    sys.exit(1)

# ==========================================================
# ⚠️ Keep this consistent with train.py (`from l2cs import MVDFGaze`);
# the class itself lives in l2cs/mvdf_gaze.py.
# ==========================================================
try:
    from l2cs import MVDFGaze 
    print("    MVDFGaze imported successfully.")
except Exception as e:
    print(f"    ❌ Error: model import failed, check the file name: {e}")
    sys.exit(1)


class ModelWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model(x)
        # Expose only pitch and yaw so thop profiles the real heads
        return outputs[0], outputs[1]


def get_efficiency_metrics():
    print("\n>>> [2/5] Initializing model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    Device: {device}")
    
    try:
        # As in train.py: ResNet50 with 90 bins for Gaze360
        model = MVDFGaze(models.resnet.Bottleneck, [3, 4, 6, 3], num_bins=90)
        model = model.to(device)
        model.eval()
        print("    Model initialized.")
    except Exception as e:
        print(f"    ❌ Model initialization failed: {e}")
        traceback.print_exc()
        return

    print("\n>>> [3/5] Computing Params and FLOPs...")
    dummy_input = torch.randn(1, 3, 224, 224).to(device) # Batch=1, 224x224
    wrapped_model = ModelWrapper(model).to(device)
    
    try:
        macs, params = profile(wrapped_model, inputs=(dummy_input,), verbose=False)
        flops = macs * 2
        print(f"    ✅ Params: {params / 1e6:.2f} M   (paper target: 28.19 M)")
        print(f"    ✅ FLOPs:  {flops / 1e9:.2f} G   (paper target: 4.03 G)")
        
        if hasattr(model, 'fc_finetune'):
            print("    ⚠️ Note: unused 'fc_finetune' layer in the model,")
            print("       it inflates Params; comment it out in l2cs.py if too high.")
    except Exception as e:
        print(f"    ❌ FLOPs computation failed: {e}")
        traceback.print_exc()

    print("\n>>> [4/5] Measuring latency and FPS...")
    print("    Warming up GPU (100 forwards; the first run is slow)...")
    
    try:
        with torch.no_grad():
            for _ in range(100):
                _ = model(dummy_input)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        iterations = 300
        print(f"    Benchmarking ({iterations} iterations)...")
        
        start_time = time.time()
        with torch.no_grad():
            for _ in range(iterations):
                _ = model(dummy_input)
                
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        end_time = time.time()

        latency_ms = (end_time - start_time) / iterations * 1000.0
        fps = 1000.0 / latency_ms

        print(f"    ✅ Latency: {latency_ms:.2f} ms   (paper target: 15.49 ms)")
        print(f"    ✅ FPS:    {fps:.2f} FPS      (paper target: 64.5 FPS)")
        
    except Exception as e:
        print(f"    ❌ Timing failed: {e}")
        traceback.print_exc()

    print("\n>>> [5/5] Done")
    print("=" * 60)
    print("⚠️ Hardware note:")
    print("    On an RTX 3090/4090 latency is far below 15.49 ms and FPS far above 64.5.")
    print("    That is expected; matching Params and FLOPs is what validates the design.")
    print("=" * 60)

if __name__ == "__main__":
    get_efficiency_metrics()