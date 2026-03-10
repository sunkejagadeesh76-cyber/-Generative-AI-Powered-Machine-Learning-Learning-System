@echo off
echo ==========================================
echo    AI ML LEARNING HUB: MAGIC FIXER
echo ==========================================
echo Step 1: Solving IDE Errors...
python -m pip install -r requirements.txt
echo.
echo Step 2: Cleaning Project Cache...
if exist __pycache__ rmdir /s /q __pycache__
echo.
echo Step 3: Starting the App...
echo Visit http://127.0.0.1:5000 in your browser!
python main.py
pause
