"""Download MiniChess-22M pretrained weights (Safetensors + FP16 ONNX + config.json) from Hugging Face."""

import argparse
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ID = "Marinc2008/minichess-22m"
DEFAULT_VERSION = "v2"

# version -> (target run folder, [(remote path in HF repo, local filename), ...])
VERSIONS = {
    "v2": (
        "minichess_v2_2d_r1",
        (
            ("v2/best_model.safetensors", "best_model.safetensors"),
            ("v2/model_fp16.onnx", "model_fp16.onnx"),
            ("v2/config.json", "config.json"),
        ),
    ),
    "v1": (
        "minichess_22m_r8_final",
        (
            ("best_model.safetensors", "best_model.safetensors"),
            ("model_fp16.onnx", "model_fp16.onnx"),
            ("config.json", "config.json"),
        ),
    ),
}


def _download_with_urllib(repo_id: str, filename: str, dest: Path) -> None:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "MiniChess-22M-Downloader/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 256
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = 100.0 * downloaded / total
                    print(
                        f"\r  -> {filename}: {downloaded / 1e6:6.2f} / {total / 1e6:.2f} MB ({pct:5.1f}%)",
                        end="",
                        flush=True,
                    )
        print()
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _download_file(repo_id: str, filename: str, dest: Path, use_hf_hub: bool) -> None:
    if use_hf_hub:
        from huggingface_hub import hf_hub_download

        cached = Path(hf_hub_download(repo_id=repo_id, filename=filename))
        shutil.copy2(cached, dest)
        print(f"  -> {filename}: OK ({dest.stat().st_size / 1e6:.2f} MB)")
    else:
        _download_with_urllib(repo_id, filename, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MiniChess-22M weights from Hugging Face")
    parser.add_argument("--repo_id", type=str, default=REPO_ID, help=f"Hugging Face repo ID (default: {REPO_ID})")
    parser.add_argument("--version", type=str, choices=sorted(VERSIONS), default=DEFAULT_VERSION, help="Model version: v2 = MiniChessFormer-2D (default), v1 = r8_final")
    parser.add_argument("--run_name", type=str, default=None, help="Override target run folder (default: depends on --version)")
    parser.add_argument("--force", action="store_true", help="Re-download files even if they already exist")
    args = parser.parse_args()

    default_run, files = VERSIONS[args.version]
    run_name = args.run_name or default_run

    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import huggingface_hub  # noqa: F401
        use_hf_hub = True
    except ImportError:
        use_hf_hub = False

    method = "huggingface_hub" if use_hf_hub else "urllib"
    print(f"[MiniChess-22M] Downloading from https://huggingface.co/{args.repo_id} via {method}")
    print(f"                Target directory: {out_dir}")

    for remote_path, filename in files:
        dest = out_dir / filename
        if dest.is_file() and not args.force:
            print(f"  -> {filename}: already present ({dest.stat().st_size / 1e6:.2f} MB), skipping (use --force to overwrite)")
            continue
        try:
            _download_file(args.repo_id, remote_path, dest, use_hf_hub=use_hf_hub)
        except (urllib.error.URLError, Exception) as exc:
            print(f"\n[ERROR] Failed to download {remote_path} from {args.repo_id}: {exc}", file=sys.stderr)
            return 1

    print("\n[OK] Weights ready. Launch the interactive Web UI with:")
    print(f"     python play_hostile.py --run_name {run_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
