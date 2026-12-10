"""Run one non-thinking chat smoke test while sampling NVIDIA memory usage.

Uses the built Rust executable and nvidia-smi only. The sampled memory includes
other GPU applications/driver allocations and is not an exact per-process peak.
Keep this instrumented run separate from warmed throughput benchmarks.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parent.parent


def snapshot(index):
    raw = subprocess.check_output([
        'nvidia-smi', f'--id={index}',
        '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits',
    ], text=True, timeout=5)
    total, used = map(int, raw.strip().split(','))
    return {'total_mib': total, 'used_mib': used}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-size', choices=['0.6B', '1.7B'], default='1.7B')
    parser.add_argument('--adapter', type=int, default=0, help='Vulkan adapter index; driver index is separately controlled')
    parser.add_argument('--nvidia-index', type=int, default=0)
    parser.add_argument('--context', type=int, default=2048)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--timeout', type=int, default=300, help='Overall generation time limit in seconds')
    parser.add_argument('--prompt', default='Explain how a CPU and a GPU differ in three short bullet points.')
    args = parser.parse_args()
    manifest_name = 'qwen3-1.7b-manifest.json' if args.model_size == '1.7B' else 'checkpoint-manifest.json'
    manifest = json.loads((ROOT / 'tools/reference' / manifest_name).read_text(encoding='utf-8'))
    model = ROOT / 'checkpoints' / f'Qwen3-{args.model_size}' / manifest['model']['revision']
    prompt = '<|im_start|>system\nYou are a concise helpful assistant.<|im_end|>\n'
    prompt += '<|im_start|>user\n' + args.prompt + '<|im_end|>\n'
    prompt += '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    command = [str(ROOT / 'target/release/infen.exe'), 'generate', '--model', str(model),
               '--device', 'vulkan', '--vulkan-adapter', str(args.adapter), '--weights', 'bf16',
               '--context', str(args.context), '--max-new-tokens', str(args.tokens),
               '--prompt', prompt, '--timings']
    prefix = ROOT / 'target' / f'qwen3-{args.model_size.lower()}-memory'
    telemetry_errors = []
    try:
        baseline = snapshot(args.nvidia_index)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        baseline = None
        telemetry_errors.append(str(error))
    samples, started = [], time.monotonic()
    with Path(str(prefix) + '-output.txt').open('w', encoding='utf-8') as output, \
            Path(str(prefix) + '-stderr.txt').open('w', encoding='utf-8') as diagnostics:
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=diagnostics)
        try:
            while process.poll() is None:
                if time.monotonic() - started > args.timeout:
                    raise TimeoutError(f'Generation exceeded {args.timeout} seconds')
                try:
                    sample = snapshot(args.nvidia_index)
                    sample['elapsed_s'] = round(time.monotonic() - started, 3)
                    samples.append(sample)
                except (OSError, subprocess.SubprocessError, ValueError) as error:
                    # Optional telemetry must not abort an otherwise valid load.
                    telemetry_errors.append(str(error))
                time.sleep(.5)
            code = process.wait()
        except BaseException:
            # Only the process created by this script is terminated on failure.
            process.terminate()
            process.wait()
            raise
    values = ([baseline['used_mib']] if baseline else []) + [s['used_mib'] for s in samples]
    peak = max(values) if values else None
    baseline_used = baseline['used_mib'] if baseline else None
    report = {'model': manifest['model'], 'context': args.context, 'requested_new_tokens': args.tokens,
              'weights': 'bf16', 'speculation': False, 'vulkan_adapter': args.adapter,
              'nvidia_index': args.nvidia_index, 'baseline_used_mib': baseline_used,
              'sampled_peak_used_mib': peak, 'sampled_peak_delta_mib': peak - baseline_used if peak is not None and baseline_used is not None else None,
              'total_mib': baseline['total_mib'] if baseline else samples[0]['total_mib'] if samples else None,
              'return_code': code, 'telemetry_errors': telemetry_errors,
              'elapsed_s': round(time.monotonic() - started, 3), 'samples': samples,
              'note': 'Whole-device sampled usage, including other processes; not an exact per-process peak. This run is instrumented, not a throughput benchmark.'}
    Path(str(prefix) + '.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, indent=2))
    print('Generated text:', str(prefix) + '-output.txt')
    if code:
        raise SystemExit(code)


if __name__ == '__main__':
    main()
