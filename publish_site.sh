#!/usr/bin/env bash
# Copy the built website into docs/, which GitHub Pages serves.
set -e
cd "$(dirname "$0")"
python site_build/build.py
rm -rf docs && mkdir -p docs/media
cp index.html thumb.jpg docs/
cp Ichara_Research_Paper_Raed_Brini.pdf docs/
cp -r media/hero media/anat docs/media/
cp media/person_*.webp docs/media/
# absolute URLs so link previews (WhatsApp, LinkedIn, email) show the image
sed -i 's#content="thumb.jpg"#content="https://raed-brini.github.io/ichara/thumb.jpg"#; s#<meta property="og:type" content="website">#<meta property="og:type" content="website"><meta property="og:url" content="https://raed-brini.github.io/ichara/">#' docs/index.html
touch docs/.nojekyll
echo "docs/ updated"
