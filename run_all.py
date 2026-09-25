"""Run the whole pipeline:  python run_all.py"""
import subprocess, sys
for script in ["data_preprocessing.py", "analysis.py", "train_model.py", "prediction.py"]:
    print("\n" + "=" * 20, script, "=" * 20)
    subprocess.run([sys.executable, f"src/{script}"], check=True)
print("\nDone. Now run:  streamlit run dashboard/app.py")
