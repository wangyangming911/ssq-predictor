# -*- coding: utf-8 -*-
"""
创建桌面快捷方式（固定霓虹图标，图标取自 EXE 内嵌 icon）。
通过 PowerShell EncodedCommand 避免中文编码问题。
"""
import base64
import subprocess

EXE = r"C:\Users\RONGRONG\Desktop\双色球智能分析预测系统\lottery_predictor.exe"
WORKDIR = r"C:\Users\RONGRONG\Desktop\双色球智能分析预测系统"
LNK = r"C:\Users\RONGRONG\Desktop\双色球智能分析预测系统.lnk"

ps = f'''
$W = New-Object -ComObject WScript.Shell
$s = $W.CreateShortcut("{LNK}")
$s.TargetPath = "{EXE}"
$s.WorkingDirectory = "{WORKDIR}"
$s.IconLocation = "{EXE},0"
$s.Description = "双色球智能分析预测系统"
$s.Save()
Write-Output "shortcut-created"
'''

enc = base64.b64encode(ps.encode("utf-16-le")).decode()
r = subprocess.run(
    ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc],
    capture_output=True, text=True,
)
print(r.stdout.strip())
if r.stderr.strip():
    print("[stderr]", r.stderr.strip())
print("exit:", r.returncode)
