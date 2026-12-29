tell application "Terminal"
	activate
	do script "TARGET=\"$HOME/Desktop/Prism\"; if [ ! -d \"$TARGET\" ]; then TARGET=\"$HOME/Documents/Projects/Prism\"; fi; cd \"$TARGET\" && /bin/bash 1_Launch_Prism.command"
end tell
