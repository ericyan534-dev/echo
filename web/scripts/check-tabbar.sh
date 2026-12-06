#!/bin/bash
# The phone's tab bar at every text size: 360, 390 and 430 px wide; Standard,
# Large and Largest; light and dark; right and left hand; the device's own
# text at 100 % and 150 %; on Listen and Settings. Uses agent-browser in one
# hidden, muted session, closed at the end.
#   web/scripts/check-tabbar.sh [base-url]
BASE=${1:-https://echo.liqianyan.com}
HERE=$(cd "$(dirname "$0")" && pwd)
MEASURE=$(cat "$HERE/tabbar-measure.js")
S=echo-tabbar-$$
export AGENT_BROWSER_ARGS="--mute-audio"
B() { agent-browser --session $S "$@" >/dev/null 2>&1; }
E() { agent-browser --session $S eval "$1" 2>/dev/null | tr -d '"'; }
trap 'agent-browser --session $S close >/dev/null 2>&1' EXIT
B open "$BASE/settings"
fails=0; n=0
for W in 360 390 430; do
  B set viewport $W 844
  for SIZE in standard large largest; do
    case $SIZE in standard) P=100;; large) P=112.5;; largest) P=125;; esac
    for THEME in light dark; do
      for HAND in right left; do
        E "localStorage.setItem('echo.setup.v1','1'); localStorage.setItem('echo.settings.v1', JSON.stringify({textSize:'$SIZE',theme:'$THEME',hand:'$HAND'})); 1" >/dev/null
        for DEVICE in 100 150; do
          for ROUTE in listen settings; do
            B open "$BASE/$ROUTE"
            # The device's text scale multiplies the chosen size, as the browser setting does.
            [ $DEVICE = 150 ] && E "document.documentElement.style.fontSize = '$(echo "$P * 1.5" | bc)%'; 1" >/dev/null
            E "document.fonts.ready.then(() => 1)" >/dev/null
            R=$(E "$MEASURE"); n=$((n + 1))
            [ $DEVICE = 100 ] && [ $THEME = light ] && [ $HAND = right ] && [ $ROUTE = listen ] && echo "  $W px, $SIZE: labels ${R%%|*}"
            if [ -n "${R#*|}" ]; then
              echo "$W px, $SIZE, $THEME, $HAND hand, device text $DEVICE %, /$ROUTE (labels ${R%%|*}): ${R#*|}"
              fails=$((fails + 1))
            fi
          done
        done
      done
    done
  done
done
if [ $fails -gt 0 ]; then echo "$fails of $n layouts have problems."; exit 1; fi
echo "The tab bar holds in all $n layouts."
