#!/usr/bin/env bash
set -euo pipefail

# Native PySide6 v5 build, using only this repository's dependencies and data.
ROOT="$(cd "$(dirname "$0")" && pwd)"
[[ "$(uname -s)" == Darwin ]] || { echo 'Run this script on macOS.' >&2; exit 1; }
[[ "${1:-v5}" == v5 && $# -le 1 ]] || { echo 'Usage: bash build_macos.sh v5' >&2; exit 1; }
ARCH="$(uname -m)"
TREE="$ROOT/v5"
SRC="$TREE/src"
PLATFORM="$TREE/platform/mac"
VENV="$ROOT/.mac-build-venv"
WORK="$TREE/build/macos-$ARCH"
STAGE="$TREE/_stage/macos-$ARCH"
DIST="$TREE/dist/macos-$ARCH"
BASE_PYTHON="${LEARNLYSIS_PYTHON:-python3.11}"

"$BASE_PYTHON" -c 'import platform,sys; assert sys.version_info[:2] == (3,11); print(platform.machine())'
"$BASE_PYTHON" -m venv "$VENV"
PY="$VENV/bin/python"
"$PY" -m pip install --upgrade pip setuptools
"$PY" -m pip install -r "$ROOT/requirements.txt" -r "$ROOT/requirements-build.txt" -r "$ROOT/requirements-ai.txt"
export QT_QPA_PLATFORM=offscreen
export PYTHONUTF8=1

"$PY" -m pytest -q "$PLATFORM/test_qtgui_hook.py"
cd "$SRC"
"$PY" -m pytest -q tests/test_smoke_imports.py
"$PY" _protect_stage.py --out "$STAGE" --require-compiled --verify
VERSION="$("$PY" -c 'import _protect_stage; print(_protect_stage.app_version())')"
cd "$STAGE"

args=(--onedir --windowed --clean --noconfirm --noupx --name Learnlysis
  --additional-hooks-dir "$PLATFORM/hooks"
  --target-arch "$ARCH" --osx-bundle-identifier org.learnlysis.app
  --icon "$PLATFORM/logo.icns" --distpath "$DIST" --workpath "$WORK" --specpath "$WORK"
  --collect-submodules hmmlearn
  --add-data "$PLATFORM/logo.icns:." --add-data "$SRC/r_refs:r_refs")

for module in analysis_stats_sequence analysis_stats_group analysis_stats_network analysis_features \
  interaction_model build_stamp secure_store integrity analysis_ml analysis_dl; do
  args+=(--hidden-import "$module")
done
for font in Regular Medium Semibold; do
  args+=(--add-data "$SRC/assets/fonts/MiSans-$font.ttf:assets/fonts")
done
for image in "$SRC/assets/"*.png; do
  args+=(--add-data "$image:assets")
done
for module in torch xgboost shap sympy mpmath tkinter IPython pytest scipy.special._cdflib; do
  args+=(--exclude-module "$module")
done
for module in QtWebEngineCore QtWebEngineWidgets QtWebChannel QtQml QtQuick QtQuickWidgets \
  Qt3DCore Qt3DRender Qt3DInput Qt3DLogic Qt3DAnimation Qt3DExtras QtBluetooth QtNfc \
  QtPositioning QtLocation QtSensors QtSerialPort QtSerialBus QtTest QtSql QtDesigner \
  QtHelp QtCharts QtDataVisualization QtVirtualKeyboard QtPdf QtTextToSpeech QtRemoteObjects QtScxml QtGamepad; do
  args+=(--exclude-module "PySide6.$module")
done
for doc in LICENSE NOTICE LGPL-3.0.txt LGPL-2.1.txt PYTHON-LICENSE.txt; do
  args+=(--add-data "$ROOT/$doc:legal")
done
args+=(--add-data "$ROOT/THIRD_PARTY_LICENSES:legal/THIRD_PARTY_LICENSES"
       --add-data "$STAGE/_ly_manifest.json:legal")

"$PY" -m PyInstaller "${args[@]}" main.py
APP="$DIST/Learnlysis.app"
test -x "$APP/Contents/MacOS/Learnlysis"

# Set version metadata before the final ad-hoc signature.
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $VERSION" "$APP/Contents/Info.plist" || \
  /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string $VERSION" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $VERSION" "$APP/Contents/Info.plist" || \
  /usr/libexec/PlistBuddy -c "Add :CFBundleVersion string $VERSION" "$APP/Contents/Info.plist"
if find "$APP" -iname '*virtualkeyboard*' -print | grep -i virtualkeyboard; then
  echo 'Unexpected unused Qt Virtual Keyboard component in package.' >&2
  exit 1
fi
codesign --force --sign - "$APP"
codesign --verify --deep --strict "$APP"
echo "Built $APP ($ARCH)"
