"""Sequential warmed model comparison with safe native stdout/stderr capture."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--context', type=int, default=2048)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--adapter', type=int, default=0)
    parser.add_argument('--prompt', default='Explain how a CPU and a GPU differ in three short bullet points.')
    args = parser.parse_args()
    if min(args.trials, args.warmups, args.context, args.tokens) < 1:
        parser.error('trials, warmups, context and tokens must be positive')
    prompt = '<|im_start|>system\nYou are a concise helpful assistant.<|im_end|>\n'
    prompt += '<|im_start|>user\n' + args.prompt + '<|im_end|>\n'
    prompt += '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    power = None
    try:
        raw = subprocess.check_output(['powershell', '-NoProfile', '-Command',
            '(Get-CimInstance -Namespace root\\wmi -ClassName BatteryStatus | Select-Object -First 1).PowerOnline'], text=True, timeout=15).strip()
        power = {'True': True, 'False': False}.get(raw)
    except (OSError, subprocess.SubprocessError):
        pass
    settings = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'power_online': power,
                'prompt': prompt, 'weights': 'bf16', 'context': args.context, 'chunk': 64,
                'requested_new_tokens': args.tokens, 'warmups': args.warmups,
                'trials': args.trials, 'speculation': False, 'vulkan_adapter': args.adapter,
                'note': 'Sequential fixed-length runs, not interleaved replicas. The benchmark generates the full token budget, including tokens after EOS; it is not a complete chat-latency test. Power is recorded at the start; thermal/OS variation is not fully controlled.'}
    (ROOT / 'target/qwen3-model-comparison-settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    for size, manifest_name in [('0.6B', 'checkpoint-manifest.json'), ('1.7B', 'qwen3-1.7b-manifest.json')]:
        manifest = json.loads((ROOT / 'tools/reference' / manifest_name).read_text(encoding='utf-8'))
        model = ROOT / 'checkpoints' / f'Qwen3-{size}' / manifest['model']['revision']
        command = [str(ROOT / 'target/release/infen_bench.exe'), str(model), prompt,
                   str(args.trials), 'vulkan', str(args.adapter), '--weights', 'bf16',
                   '--context', str(args.context), '--chunk', '64',
                   '--max-new-tokens', str(args.tokens), '--warmups', str(args.warmups)]
        print(f'Benchmarking {size} sequentially...', flush=True)
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                encoding='utf-8', timeout=240)
        log = ROOT / 'target' / f'qwen3-{size.lower()}-comparison.log'
        log.write_text(result.stdout + '\n' + result.stderr, encoding='utf-8')
        if result.returncode:
            print(f'Benchmark failed with exit {result.returncode}; inspect {log}', flush=True)
            raise SystemExit(result.returncode)
        summary = next((line for line in result.stdout.splitlines() if line.startswith('summary ')), None)
        if summary is None:
            raise RuntimeError(f'Missing benchmark summary; inspect {log}')
        print(summary, flush=True)


if __name__ == '__main__':
    main()
