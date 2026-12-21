#!/usr/bin/env bash
# 밤새 수집: stage6_collect.py가 중간에 끊기면(CARLA 서버가 죽는 등) 서버를 다시 켜고 이어서 모은다.
# 사용법 (cits_backend 환경을 켠 터미널에서):
#   bash ~/rv/run_overnight.sh 100000          # Town10HD 목표 장수 (이미 모은 것 포함)
# 멈추려면 Ctrl+C. 끝난 에피소드는 모두 저장되어 있고, 다시 실행하면 이어서 모은다.
TARGET=${1:-100000}
CARLA_SH=${CARLA_SH:-$(find ~ -maxdepth 4 -name CarlaUE4.sh 2>/dev/null | head -1)}
if [ -z "$CARLA_SH" ]; then
  echo "CarlaUE4.sh를 찾지 못했습니다. 이렇게 실행하세요: CARLA_SH=/경로/CarlaUE4.sh bash ~/rv/run_overnight.sh $TARGET"
  exit 1
fi
LOG=~/rv/collect_overnight.log
echo "CARLA: $CARLA_SH | 목표 $TARGET장 | 기록: $LOG"

start_carla() {
  pkill -f CarlaUE4-Linux; sleep 5
  (cd "$(dirname "$CARLA_SH")" && nohup ./CarlaUE4.sh -prefernvidia -quality-level=Low -RenderOffScreen -nosound > ~/rv/carla_server.log 2>&1 &)
  sleep 40                                   # 서버가 뜰 때까지 대기
}
trap 'echo "멈춤 (Ctrl+C)"; exit 0' INT TERM

pgrep -f CarlaUE4-Linux > /dev/null || start_carla
for try in $(seq 1 30); do
  python ~/rv/stage6_collect.py --towns "Town10HD_Opt:$TARGET" 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then
    echo "[$(date '+%m/%d %H:%M')] 완료" | tee -a "$LOG"
    break
  fi
  echo "[$(date '+%m/%d %H:%M')] 수집이 끊김 (${try}번째) → CARLA를 다시 켜고 이어서 모음" | tee -a "$LOG"
  start_carla
done
