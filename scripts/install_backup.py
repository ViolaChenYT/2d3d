import pathlib, plistlib, subprocess, os, sys
root = pathlib.Path(__file__).resolve().parents[1]
p = pathlib.Path.home() / 'Library/LaunchAgents/com.yc1709.2d3d-backup.plist'
p.parent.mkdir(parents=True, exist_ok=True)
log = pathlib.Path.home() / 'Library/Logs/2d3d-backup.log'
config = {'Label':'com.yc1709.2d3d-backup','ProgramArguments':[sys.executable,str(root/'scripts/github_backup.py')], 'WorkingDirectory':str(root), 'StartCalendarInterval':{'Hour':0,'Minute':0}, 'StandardOutPath':str(log),'StandardErrorPath':str(log),'EnvironmentVariables':{'PATH':'/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin','TZ':'America/New_York'}}
p.write_bytes(plistlib.dumps(config))
subprocess.run(['launchctl','bootout',f'gui/{os.getuid()}',str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run(['launchctl','bootstrap',f'gui/{os.getuid()}',str(p)],check=True)
print(p)
