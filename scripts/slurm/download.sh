# Sourced by fetch_eval_data.sh and fetch_llava_data.sh, after config.sh.

start_download() {  # start_download <folder for temporary files> <GB that must be free>
  local free
  TMP="$1"; mkdir -p "$TMP"
  exec 9>"$TMP/lock"
  flock -n 9 || die "another $(basename "$0") is already running"
  free=$(df -Pk "$TMP" | awk 'NR==2 {print int($4 / 1048576)}')
  [ "$free" -ge "$2" ] || die "only $free GB free on the disk of $TMP, need $2"
}

get() {  # get <url> <file> <bytes>   resumes; the size check catches truncated files and error pages
  local url=$1 out=$2 size=$3 part="$2.part" try have
  [ "$(stat -c %s "$out" 2>/dev/null || echo 0)" != "$size" ] || return 0
  mkdir -p "$(dirname "$out")"
  for try in $(seq 20); do
    have=$(stat -c %s "$part" 2>/dev/null || echo 0)
    [ "$have" -le "$size" ] || { rm -f "$part"; have=0; }
    if [ "$have" = "$size" ]; then mv "$part" "$out"; return 0; fi
    [ "$try" = 1 ] || { echo "   retry $try, $((have / 1048576)) of $((size / 1048576)) MB so far"; sleep "${RETRY_WAIT:-10}"; }
    curl -fsSL --connect-timeout 30 --speed-limit 1000 --speed-time 60 -C - -o "$part" "$url" || true
  done
  die "could not download $url"
}
