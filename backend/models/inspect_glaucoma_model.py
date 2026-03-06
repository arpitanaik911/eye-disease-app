import torch

path = "unet_glaucoma_with_metrics.pt"

print("\nLoading checkpoint structure...\n")

try:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
except:
    ckpt = torch.load(path, map_location="cpu")

print("Loaded type:", type(ckpt))

# Case 1: checkpoint has state_dict
if isinstance(ckpt, dict) and "state_dict" in ckpt:
    sd = ckpt["state_dict"]
# Case 2: checkpoint itself is state_dict
elif isinstance(ckpt, dict):
    sd = ckpt
# Case 3: whole model
else:
    sd = ckpt.state_dict()

print("\n=== FIRST 200 KEYS ===\n")
for k in list(sd.keys())[:200]:
    print(k)
