@echo off
setlocal
echo.
echo --- AI Tutor: Fast Fix and Run ---
echo.


REM 2. Install Flask
echo [2/3] Step 2: Setting up Flask...
echo Checking Python path:
where python
echo.
pip install -r requirements.txt
echo.
echo [OK] Flask is ready.
echo.

REM 3. Run the application
echo [3/3] Step 3: Starting your AI Tutor...
echo Visit http://127.0.0.1:5000 once it loads!
echo.
python main.py

pause
