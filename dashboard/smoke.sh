set -eu
token=$(printf "%064d" 1)
GPUCPU_DASHBOARD_ADMIN_TOKEN="$token" "$1" 18765 "$2" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
url=http://127.0.0.1:18765
for i in $(seq 1 30); do
  if curl -fsS "$url/api/health" > /tmp/dashboard-health-$$; then break; fi
  sleep .1
done
grep -F '"cluster_connected":false' /tmp/dashboard-health-$$
rm -f /tmp/dashboard-health-$$
curl -fsS "$url/api/overview" | grep -F '"nodes":null'
curl -fsS "$url/" | grep -F 'Cluster overview'
test "$(curl -s -o /dev/null -w '%{http_code}' "$url/missing")" = 404

resources=$(curl -fsS "$url/api/local-resources")
printf '%s\n' "$resources" | grep -E '"cpu_threads":[1-9][0-9]*'
printf '%s\n' "$resources" | grep -E '"memory_total_bytes":[1-9][0-9]*'
printf '%s\n' "$resources" | grep -E '"memory_available_bytes":[0-9]+'

curl -fsS "$url/api/nodes" | grep -F '"nodes":[]'
test "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$url/api/nodes/a/disable")" = 403
test "$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Authorization: Bearer wrong" "$url/api/nodes/a/disable")" = 403
test "$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Authorization: Bearer $token" "$url/api/nodes/a/disable")" = 409
