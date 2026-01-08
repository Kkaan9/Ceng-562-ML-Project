import os
import subprocess
import time

def run_all_trainings():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(root_dir, 'src')

    print(f"Starting Batch Training... ({time.strftime('%H:%M:%S')})")
    print("="*60)

    start_global = time.time()
    
    for root, dirs, files in os.walk(src_dir):
        for file in files:
            if file.startswith("train_") and file.endswith(".py"):
                script_path = os.path.join(root, file)
                relative_path = os.path.relpath(script_path, root_dir)
                
                print(f"\n  Running: {relative_path}")
                print("-" * 40)
                
                try:
                    start_time = time.time()
                    subprocess.run(["python", script_path], check=True)
                    elapsed = time.time() - start_time
                    print(f"Completed ({elapsed:.2f} s)")
                    
                except subprocess.CalledProcessError as e:
                    print(f" Error: Failed to run {file}")
                    print(e)
                except Exception as e:
                    print(f" Unexpected Error: {e}")

    total_time = time.time() - start_global
    print("\n" + "="*60)
    print(f"All training sessions completed! Total Time: {total_time/60:.2f} min")

if __name__ == "__main__":
    run_all_trainings()