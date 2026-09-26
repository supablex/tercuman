#!/bin/zsh
# Kullanım: ./build.sh          -> dist/Tercuman.app
#           ./build.sh install  -> ayrıca /Applications içine kopyalar
set -e
cd "$(dirname "$0")"
APP="dist/Tercuman.app"
rm -rf dist build
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" build
cp Tercuman.swift build/
swiftc -O build/Tercuman.swift -o "$APP/Contents/MacOS/Tercuman" -framework Cocoa -framework AVFoundation -framework Carbon
cp Info.plist "$APP/Contents/Info.plist"
codesign --force --sign - "$APP" >/dev/null
if [[ "$1" == "install" ]]; then
	osascript -e 'tell application id "com.gurayyilmaz.tercuman" to quit' 2>/dev/null || true
	rm -rf /Applications/Tercuman.app
	cp -R "$APP" /Applications/
	echo "Yüklendi: /Applications/Tercuman.app"
fi
echo "Hazır: $APP"
