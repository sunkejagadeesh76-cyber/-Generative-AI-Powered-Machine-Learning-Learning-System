import subprocess
import sys
import os

def install_and_run():
    print("--- AI Tutor: Environment Self-Heal ---")
    
    # List of essential libraries
    libs = ["flask"]
    
    for lib in libs:
        try:
            print(f"Checking {lib}...")
            __import__(lib)
            print(f"  - {lib} is already installed.")
        except ImportError:
            print(f"  - {lib} is missing. Installing for your IDE...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", lib])
                print(f"  - Successfully installed {lib}!")
            except Exception as e:
                print(f"  - Failed to install {lib}: {e}")
                print("  - Please run: pip install flask --user")
                return

    print("\nEnvironment is now ready! Starting the Learning Hub...")
    print("--------------------------------------------------")
    print("Visit http://127.0.0.1:5000 in your browser.")
    print("--------------------------------------------------")
    
    # Run main.py
    try:
        subprocess.run([sys.executable, "main.py"])
    except KeyboardInterrupt:
        print("\nStopping...")

if __name__ == "__main__":
    install_and_run()
