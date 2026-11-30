"""
Последовательно обучает модели по списку конфигов: src/train.py на каждый, по очереди.

Перед первым запуском проверяются все конфиги — загрузка и сборка модели (на CPU, без обучения), — чтобы
ошибка в последнем конфиге не всплыла через несколько часов. Там же:
    - одинаковые output.dir/run_name у двух конфигов — ошибка (второй продолжил бы прогон первого);
    - если в папке прогона уже есть latest.pt, train.py продолжит с него — об этом печатается предупреждение.

Упавший прогон не останавливает остальные. Вывод каждого прогона дублируется в <output.dir>/<run_name>/stdout.log.

    python scripts/run_configs.py configs/toys_temporal/sasrec_text_*.yaml
    python scripts/run_configs.py configs/toys_temporal/sasrec_text_std_dot.yaml configs/toys_temporal/sasrec_text_z_dot.yaml
"""
import argparse
import contextlib
import glob
import io
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))


def expand(patterns: list[str]) -> list[Path]:
    """Пути и маски (PowerShell сам их не раскрывает) → список конфигов без повторов, в порядке аргументов."""
    paths = []
    for pattern in patterns:
        matched = sorted(glob.glob(pattern, root_dir=ROOT)) if glob.has_magic(pattern) else [pattern]
        if not matched:
            raise SystemExit(f'Нет конфигов по маске {pattern}')
        paths += [Path(p) for p in matched if Path(p) not in paths]
    return paths


def preflight(configs: list[Path]) -> dict[Path, Path]:
    """Загружает и собирает каждую модель; возвращает конфиг → папка прогона. При ошибках — выход."""
    from builders import load_model_config

    run_dirs, errors = {}, []
    for path in configs:
        try:
            spec, cfg = load_model_config(ROOT / path)
            with contextlib.redirect_stdout(io.StringIO()):
                spec.build(cfg)
        except Exception as e:
            errors.append(f'{path}: {e}')
            continue
        run_dirs[path] = Path(cfg.output.dir) / cfg.output.run_name

    seen = {}
    for path, run_dir in run_dirs.items():
        if run_dir in seen:
            errors.append(f'{path}: тот же прогон {run_dir}, что у {seen[run_dir]}')
        seen.setdefault(run_dir, path)
    if errors:
        raise SystemExit('Конфиги не прошли проверку, ничего не запущено:\n  ' + '\n  '.join(errors))

    for path, run_dir in run_dirs.items():
        if (ROOT / run_dir / 'latest.pt').exists():
            print(f'! {path}: в {run_dir} уже есть latest.pt — обучение продолжится с него')
    return run_dirs


def run(config: Path, run_dir: Path) -> int:
    """src/train.py --config config; вывод — в консоль и в run_dir/stdout.log."""
    log_path = ROOT / run_dir / 'stdout.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    with open(log_path, 'a', encoding='utf-8') as log:
        log.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} {config} =====\n')
        proc = subprocess.Popen([sys.executable, 'src/train.py', '--config', str(config)], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace')
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        return proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description='Последовательное обучение по списку конфигов.')
    parser.add_argument('configs', nargs='+', help='пути к yaml или маски, например configs/toys_temporal/sasrec_text_*.yaml')
    args = parser.parse_args()

    configs = expand(args.configs)
    print(f'Конфигов: {len(configs)}\n  ' + '\n  '.join(map(str, configs)))
    run_dirs = preflight(configs)
    print('Проверка пройдена.')

    results = {}
    for i, config in enumerate(configs, 1):
        print(f'\n===== [{i}/{len(configs)}] {config} -> {run_dirs[config]} =====', flush=True)
        start = time.time()
        code = run(config, run_dirs[config])
        results[config] = (code, time.time() - start)
        if code != 0:
            print(f'!!! {config} завершился с кодом {code}', flush=True)

    print('\nИтог:')
    for config, (code, seconds) in results.items():
        print(f'  {"OK  " if code == 0 else "FAIL"} {seconds / 60:6.1f} мин  {config}')
    if any(code != 0 for code, _ in results.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
