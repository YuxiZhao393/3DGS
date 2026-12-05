"""Single pinned weight specification and pre-training verification."""
from reconstruction.common.resources import resource
from .protocol import ROOT, read_json, sha256

MODELS = {
    "DIG-UESTC/GeoQuery": ("78862f07c9711f6b384215073838a90be457365e", ["geoquery_window_size3_down1.pkl"], "geoquery"),
    "stabilityai/sd-turbo": ("b261bac6fd2cf515557d5d0707481eafa0485ec2", [
        "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "text_encoder/model.safetensors",
        "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors", "LICENSE.md"], "sd-turbo"),
}
_verified_signature = None


def verify_weights():
    global _verified_signature
    base = resource("weights.part3")
    manifest_file = base / "download_manifest.json"
    manifest = read_json(manifest_file)
    if not manifest.get("complete") or set(manifest.get("models", {})) != set(MODELS):
        raise RuntimeError("Pinned weights download is not complete")
    signature = [sha256(manifest_file)]
    paths = []
    for repo, (revision, filenames, folder) in MODELS.items():
        item = manifest["models"][repo]
        if item.get("revision") != revision or set(item.get("files", {})) != set(filenames):
            raise ValueError(f"Unexpected model revision or incomplete file list: {repo}")
        for name in filenames:
            path = base / folder / name
            stat = path.stat()
            if stat.st_size != item["files"][name]["bytes"]:
                raise ValueError(f"Weight size mismatch: {name}")
            signature.append((str(path), stat.st_size, stat.st_mtime_ns))
            paths.append((path, item["files"][name]["sha256"]))
    if signature != _verified_signature:
        for path, expected in paths:
            if sha256(path) != expected:
                raise ValueError(f"Weight checksum mismatch: {path.name}")
        _verified_signature = signature
    return {"manifest_sha256": signature[0], "verified_bytes": sum(path.stat().st_size for path, _ in paths)}
