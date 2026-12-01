"""Master runner for all R1-R19 figure scripts."""
import sys, os, importlib, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

scripts = [f'make_R{i}' for i in range(1, 20)]
failed = []
done = []

for name in scripts:
    try:
        mod = importlib.import_module(name)
        mod.make()
        done.append(name)
    except Exception as e:
        print(f'\n!!! FAILED: {name}')
        traceback.print_exc()
        failed.append((name, str(e)))

print(f'\n=== DONE: {len(done)}/{len(scripts)} ===')
if failed:
    print('FAILED:')
    for n, e in failed:
        print(f'  {n}: {e}')
