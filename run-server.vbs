' Whisper Recorder — silent launcher for Task Scheduler
' Runs python.exe in a hidden window; WScript waits so the
' Task Scheduler task stays "Running" until the server stops.
Dim WshShell
Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "C:\Users\soka7\whisper-recorder"
WshShell.Run """C:\Users\soka7\whisper-recorder\.venv\Scripts\python.exe"" -m uvicorn main:app --host 127.0.0.1 --port 8100", 0, True
Set WshShell = Nothing
