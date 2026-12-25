#!/bin/sh
# Builds python_reference/qre/web/static/story.css with Tailwind (pinned in package.json) and copies the story's
# fonts next to it. The output is committed, so the app and its Docker image need no Node; CI rebuilds it and fails if
# the committed file is out of date.   cd deploy/tailwind && npm ci && ./build.sh
set -e
cd "$(dirname "$0")"
STATIC=../../python_reference/qre/web/static
mkdir -p "$STATIC/vendor/fonts"
for f in fraunces/files/fraunces-latin-wght-normal.woff2 plus-jakarta-sans/files/plus-jakarta-sans-latin-wght-normal.woff2 \
         jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2; do
  cp "node_modules/@fontsource-variable/$f" "$STATIC/vendor/fonts/"
done
{
  echo "Fonts in this folder, from the @fontsource-variable npm packages (versions in deploy/tailwind/package.json):"
  echo "Fraunces, Plus Jakarta Sans and JetBrains Mono, each under the SIL Open Font License 1.1, reproduced below."
  for p in fraunces plus-jakarta-sans jetbrains-mono; do echo; echo "== $p"; cat "node_modules/@fontsource-variable/$p/LICENSE"; done
} > "$STATIC/vendor/fonts/LICENSE.txt"
npx --no-install tailwindcss -c tailwind.config.js -i input.css -o "$STATIC/story.css" --minify
