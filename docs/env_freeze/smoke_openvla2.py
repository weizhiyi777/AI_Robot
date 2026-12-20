"""P5-0 v2: OpenVLA-OFT 完整 predict_action 冒烟 (int8 + L1 head + proprio)."""
import json, sys, time
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

sys.path.insert(0, "/hy-tmp")
MODEL = "/hy-tmp/models/oft-object"

print("[1] 加载 int8 模型 ...", flush=True)
bnb = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForVision2Seq.from_pretrained(
    MODEL, quantization_config=bnb, trust_remote_code=True,
    torch_dtype=torch.bfloat16, device_map={"": 0},
)
model.eval()
model.norm_stats = json.load(open(MODEL + "/dataset_statistics.json"))
KEY = list(model.norm_stats.keys())[0]
print("    norm key:", KEY, flush=True)
proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)

from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import ProprioProjector

def load_sd(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

llm_dim = model.llm_dim
head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7)
head.load_state_dict(load_sd(MODEL + "/action_head--150000_checkpoint.pt"))
head = head.to(torch.bfloat16).cuda().eval()
prop = ProprioProjector(llm_dim=llm_dim, proprio_dim=8)
prop.load_state_dict(load_sd(MODEL + "/proprio_projector--150000_checkpoint.pt"))
prop = prop.to(torch.bfloat16).cuda().eval()
print("[2] head + proprio projector 就绪 (llm_dim=%d)" % llm_dim, flush=True)

img = Image.fromarray((np.random.rand(256, 256, 3) * 255).astype("uint8"))
instruction = "pick up the alphabet soup and place it in the basket"
inputs = proc(instruction, img)
inputs = {
    k: (v.to("cuda", dtype=torch.bfloat16) if k == "pixel_values" and torch.is_tensor(v)
        else v.to("cuda") if torch.is_tensor(v) else v)
    for k, v in inputs.items()
}

from prismatic.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE, NormalizationType

def normalize_proprio(proprio, stats):
    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
        hi, lo = np.array(stats["q99"]), np.array(stats["q01"])
    else:
        mask = stats.get("mask", np.ones_like(stats["min"], dtype=bool))
        hi, lo = np.array(stats["max"]), np.array(stats["min"])
    return np.clip(np.where(mask, 2 * (proprio - lo) / (hi - lo + 1e-8) - 1, proprio), -1.0, 1.0)
state = np.zeros(8, dtype=np.float32)
state_n = normalize_proprio(state, model.norm_stats[KEY]["proprio"])
proprio_t = torch.from_numpy(state_n).unsqueeze(0).to("cuda", dtype=torch.bfloat16)

lat = []
for _ in range(3):
    t0 = time.perf_counter()
    with torch.no_grad():
        action, _ = model.predict_action(
            **inputs, unnorm_key=KEY, do_sample=False,
            proprio=proprio_t, proprio_projector=prop,
            action_head=head, use_film=False,
        )
    torch.cuda.synchronize()
    lat.append(time.perf_counter() - t0)
print("[3] predict_action 延迟: " + str([round(x, 2) for x in lat]) + " s", flush=True)
print("    action shape:", np.asarray(action).shape, flush=True)
print("    action[0]: " + str(np.round(np.asarray(action)[0], 3)), flush=True)
print("    峰值显存: %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
print("SMOKE2_OK", flush=True)
